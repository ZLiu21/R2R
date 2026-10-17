"""
Utilities for the 10 UEA multivariate benchmarks used by
``main_r2r_unishape_10uea.py``.

Covers: arff loading (with npy cache), NaN filling / resizing to 512,
a channel-agnostic PSG query extractor and the multivariate dataset /
evaluation helpers (accuracy + macro-F1).
"""

import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from scipy.interpolate import interp1d
from sklearn.metrics import accuracy_score, f1_score

from utils.util import PSGQueryGPU

# the 10 multivariate datasets reported in Table 12 of the Mantis paper
UEA10_DATASETS = [
    "CharacterTrajectories",
    "DuckDuckGeese",
    "EigenWorms",
    "FaceDetection",
    "HandMovementDirection",
    "Handwriting",
    "MotorImagery",
    "NATOPS",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
]

# datasets with many samples -> one epoch is expensive, they get a smaller epoch budget
LARGE_UEA_DATASETS = {"FaceDetection", "SpokenArabicDigits", "CharacterTrajectories"}


def move_to_device(obj, device):
    """Move a tensor / list of tensors to ``device`` (no-op if already there)."""
    if isinstance(obj, (list, tuple)):
        return [o.to(device, non_blocking=True) for o in obj]
    return obj.to(device, non_blocking=True)


def is_oom_error(exc):
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def wait_for_free_memory(device, min_free_gb, max_wait_s=1800, poll_s=60):
    """Block until the GPU has ``min_free_gb`` free, so two parallel jobs do not
    hit their peak allocation at the same time. Gives up after ``max_wait_s``.
    """
    if min_free_gb <= 0:
        return
    waited = 0
    while waited < max_wait_s:
        free_b, _ = torch.cuda.mem_get_info(device)
        free_gb = free_b / 2**30
        if free_gb >= min_free_gb:
            return
        print(
            f"[mem-gate] only {free_gb:.1f} GB free on {device}, "
            f"waiting for {min_free_gb} GB ({waited}s)",
            flush=True,
        )
        time.sleep(poll_s)
        waited += poll_s
    print(f"[mem-gate] timeout after {max_wait_s}s, starting anyway", flush=True)


def load_uea_dataset(dataroot, dataset, cache_dir=None):
    """Load a UEA dataset from the arff archive, caching the parsed arrays as .npy.

    Returns (train_x, train_y, test_x, test_y, num_classes) with x of shape
    (n_samples, n_channels, seq_len) and y as int64 labels in [0, num_classes).
    """
    if cache_dir is None:
        cache_dir = os.path.join(dataroot, "_npy_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, dataset + ".npz")

    if os.path.isfile(cache_file):
        z = np.load(cache_file, allow_pickle=True)
        train_x, train_y, test_x, test_y = z["train_x"], z["train_y"], z["test_x"], z["test_y"]
    else:
        from aeon.datasets import load_from_arff_file

        train_x, train_y = load_from_arff_file(
            os.path.join(dataroot, dataset, dataset + "_TRAIN.arff")
        )
        test_x, test_y = load_from_arff_file(
            os.path.join(dataroot, dataset, dataset + "_TEST.arff")
        )
        train_x = np.asarray(train_x, dtype=np.float32)
        test_x = np.asarray(test_x, dtype=np.float32)
        train_y = np.asarray(train_y).astype(str)
        test_y = np.asarray(test_y).astype(str)
        np.savez_compressed(
            cache_file, train_x=train_x, train_y=train_y, test_x=test_x, test_y=test_y
        )

    classes = np.unique(np.concatenate([train_y, test_y]))
    label_map = {c: i for i, c in enumerate(classes)}
    train_y = np.array([label_map[c] for c in train_y], dtype=np.int64)
    test_y = np.array([label_map[c] for c in test_y], dtype=np.int64)

    return (train_x.astype(np.float32), train_y, test_x.astype(np.float32), test_y, len(classes))


def fill_nan_mv(x):
    """Replace NaNs (unequal-length series are arff-padded with NaN) per series/channel."""
    x = np.array(x, dtype=np.float32, copy=True)
    nan_mask = np.isnan(x)
    if not nan_mask.any():
        return x
    ch_mean = np.nanmean(np.where(nan_mask, np.nan, x), axis=2, keepdims=True)
    ch_mean = np.nan_to_num(ch_mean, nan=0.0)
    x = np.where(nan_mask, np.broadcast_to(ch_mean, x.shape), x)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def resize_series_mv(x, new_size=512, batch=512):
    """Linearly resample (N, C, L) to (N, C, new_size)."""
    n, c, l = x.shape
    if l == new_size:
        return x.astype(np.float32)
    x_old = np.linspace(0, 1, l)
    x_new = np.linspace(0, 1, new_size)
    out = np.empty((n, c, new_size), dtype=np.float32)
    for i in range(0, n, batch):
        chunk = x[i : i + batch]
        out[i : i + batch] = interp1d(x_old, chunk, kind="linear", axis=-1)(x_new)
    return out


def normalize_mv(x, norm="norm"):
    """Per series & per channel z-normalization of (N, C, L)."""
    if norm == "no-norm":
        return x.astype(np.float32)
    std_ = x.std(axis=2, keepdims=True)
    std_[std_ == 0] = 1.0
    return ((x - x.mean(axis=2, keepdims=True)) / std_).astype(np.float32)


class ChannelMeanEncoder(nn.Module):
    """Wraps a univariate frozen encoder so it accepts (B, C, L) inputs.

    Every channel is embedded independently and the embeddings are averaged, so the
    output dimension does not depend on the number of channels. This keeps the query
    embeddings of a multivariate dataset comparable with the univariate knowledge base.
    """

    def __init__(self, encoder, max_series_per_forward=2048):
        super().__init__()
        self.encoder = encoder
        self.max_series_per_forward = max_series_per_forward

    @torch.no_grad()
    def forward(self, x):
        b, c, l = x.shape
        flat = x.reshape(b * c, 1, l)
        outs = []
        for i in range(0, flat.shape[0], self.max_series_per_forward):
            out = self.encoder(flat[i : i + self.max_series_per_forward])
            if isinstance(out, tuple):
                out = out[0]
            outs.append(out)
        out = torch.cat(outs, dim=0)
        return out.reshape(b, c, out.shape[-1]).mean(dim=1)

    def fit(self, x):  # API compatibility with the rocket feature extractors
        return self


class MVPSGQueryGPU(PSGQueryGPU):
    """PSGQueryGPU whose hand-crafted PSG block has a channel-independent size.

    The original implementation concatenates (env_max, turning_points, peak_pos) over
    channels, i.e. 3 * C features, which would not match the univariate knowledge base.
    Here the three statistics are averaged over channels, giving 3 features for any C
    (identical to the original behaviour when C == 1).
    """

    # rocket convolutions materialise (B, C * 84, L) tensors; cuda conv1d uses 32-bit
    # indexing, so the transform batch has to shrink when the channel count is large
    _MAX_CONV_ELEMS = 1.0e9
    _MAX_FLAT_SERIES = 20000

    def _safe_batch_size(self, num_channels, seq_len):
        num_channels = max(int(num_channels), 1)
        if self.type_backbone in ("minirocket", "multirocket"):
            limit = int(self._MAX_CONV_ELEMS // (num_channels * 84 * max(seq_len, 1)))
        else:
            limit = int(self._MAX_FLAT_SERIES // num_channels)
        return max(4, min(self.batch_size, limit))

    def fit(self, x, y=None):
        n, c, l = x.shape
        self.batch_size = self._safe_batch_size(c, l)
        if self.mrf_raw is None:
            x = x[: min(n, self.batch_size)]
        return super().fit(x, y)

    def _extract_psg_features_torch(self, x_tensor):
        n, c, l = x_tensor.shape
        envelope = torch.nn.functional.avg_pool1d(
            torch.abs(x_tensor), kernel_size=min(11, l), stride=1, padding=min(11, l) // 2
        )
        f_env_max = torch.max(envelope, dim=-1)[0].mean(dim=1, keepdim=True)
        diff = torch.diff(x_tensor, dim=-1)
        turning_points = (
            ((diff[:, :, 1:] * diff[:, :, :-1]) < 0).float().mean(dim=-1).mean(dim=1, keepdim=True)
        )
        f_peak_pos = (torch.argmax(torch.abs(x_tensor), dim=-1).float() / l).mean(
            dim=1, keepdim=True
        )
        return torch.cat([f_env_max, turning_points, f_peak_pos], dim=1)


class MVDataset(data.Dataset):
    """(N, C, L) tensors + optional pre-computed query features."""

    def __init__(self, dataset, m_feat, target):
        self.dataset = dataset
        self.target = target
        self.m_feat = None
        if m_feat is not None:
            self.m_feat = [f.clone().detach().float() for f in m_feat]

    def __getitem__(self, index):
        x = self.dataset[index]
        y = self.target[index]
        if self.m_feat is None:
            return x, torch.zeros(1), y
        return x, [f[index] for f in self.m_feat], y

    def __len__(self):
        return len(self.target)


@torch.no_grad()
def evaluate_model_mv(loader, models, index_raw=None, use_r2r=True, amp=True, device="cuda:0"):
    """Ensemble evaluation returning (mean loss, accuracy, macro-F1)."""
    total_loss, total_samples = 0.0, 0
    pred_probs, real_labels = [], []

    for m in models:
        m.eval()

    autocast = torch.cuda.amp.autocast(enabled=amp, dtype=torch.bfloat16)
    for x, m_features, y in loader:
        x, y = move_to_device(x, device), move_to_device(y, device)
        bsz = y.size(0)
        feats = move_to_device(m_features, device) if use_r2r else None
        batch_probs = []
        for m in models:
            with autocast:
                logits, loss = m(x, y, feats, index_raw)
            total_loss += loss.item() * bsz
            batch_probs.append(torch.softmax(logits.float(), dim=-1).unsqueeze(0))
        pred_probs.append(torch.cat(batch_probs, dim=0).mean(dim=0).cpu().numpy())
        real_labels.append(y.cpu().numpy())
        total_samples += bsz

    pred_probs = np.concatenate(pred_probs)
    real_labels = np.concatenate(real_labels)
    pred_labels = np.argmax(pred_probs, axis=1)

    return (
        total_loss / max(total_samples, 1),
        accuracy_score(real_labels, pred_labels),
        f1_score(real_labels, pred_labels, average="macro"),
    )


def save_uea_result(save_path, row):
    """Append one result row to a csv file (creating the header on first write)."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    file_exists = os.path.isfile(save_path)
    current_id = 1
    if file_exists:
        with open(save_path, "r", encoding="utf-8") as f:
            current_id = max(sum(1 for _ in f), 1)
    row = dict(id=current_id, **row)
    with open(save_path, mode="a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"[save] {save_path} <- {row}")


def build_query_extractor(
    backbone,
    device,
    random_seed=42,
    univariate=False,
    unishape_ckpt=None,
    seq_len=512,
    num_classes=2,
    batch_size=None,
):
    """Create the frozen query encoder used to embed queries / the knowledge base.

    backbone: 'minirocket' | 'multirocket' | 'unishape'
    univariate: build the variant used for the (univariate) knowledge base stream.
    """
    # the knowledge base is univariate, so larger transform batches fit easily
    if batch_size is None:
        batch_size = 1024 if univariate else 256

    if backbone in ("minirocket", "multirocket"):
        return MVPSGQueryGPU(
            random_state=random_seed, device=device, type_backbone=backbone, batch_size=batch_size
        )

    zero_shot_models = []
    if backbone == "unishape":
        from types import SimpleNamespace
        from models.unishapemodel_zeroshot import UniShapeModel as UniShapeZeroShot
        from utils.util import load_pretrained_model

        for s_len in [1, 2, 4]:
            config = SimpleNamespace()
            config.in_channels = 128
            config.num_class = num_classes
            config.seq_len = seq_len
            config.model_series_size = seq_len
            config.input_size = 1
            config.out_channels = num_classes
            config.window_emb_dim = 128
            config.window_size = 16
            config.stride = 16
            config.scale_len = 4
            config.load_checkpoint_path = unishape_ckpt
            zs = UniShapeZeroShot(
                config=config,
                series_size=config.model_series_size // s_len,
                in_channels=config.in_channels,
                window_emb_dim=config.window_emb_dim,
                out_channels=config.out_channels,
                window_size=config.window_size,
                stride=config.stride,
                shape_alpha=0.01,
                shape_sparse_ratio=0.6,
                scale_len=4,
            )
            zs = load_pretrained_model(config, zs).to(device).eval()
            zero_shot_models.append(ChannelMeanEncoder(zs).to(device).eval())
    else:
        raise ValueError(f"unknown query backbone: {backbone}")

    return MVPSGQueryGPU(
        random_state=random_seed,
        device=device,
        batch_size=batch_size,
        type_backbone=backbone,
        zero_shot_models=zero_shot_models,
    )


def timed(fn, *fn_args, **fn_kwargs):
    t0 = time.time()
    out = fn(*fn_args, **fn_kwargs)
    return out, time.time() - t0
