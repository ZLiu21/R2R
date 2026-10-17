import os
import sys
import random
import json
import logging

import csv
import numpy as np
from scipy.interpolate import interp1d
from sklearn.metrics import classification_report
import torch
import time
import torch.distributed as dist
import random
import torch.utils.data as data
from torch import optim, nn
from timm.optim import Lars, Lamb
from timm.scheduler import StepLRScheduler, PlateauLRScheduler, CosineLRScheduler
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from sklearn.metrics import accuracy_score
from datapre.preprocessing import transfer_labels, load_data_raw_spilt, load_30newdata_raw_spilt
from aeon.transformations.collection.convolution_based import MiniRocket
from sklearn.base import BaseEstimator, TransformerMixin
import torch.nn.functional as F
from datapre.dataloader import get_dataloader
from scipy.interpolate import interp1d
import faiss
import gc
from tsai.models.all import MiniRocketFeatures
from tsai.models.all import MultiRocketFeaturesPlus
from torch.utils.data import DataLoader, TensorDataset
import random
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA


def set_seed(args):
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)


def cross_entropy():
    loss = nn.CrossEntropyLoss()
    return loss


def build_loss(args):
    if args.loss == "cross_entropy":
        return cross_entropy()


def build_dataset_raw_split(args):
    train_x, train_target, test_x, test_target, num_classes = load_data_raw_spilt(
        args.dataroot, args.dataset
    )

    train_target = transfer_labels(train_target)
    test_target = transfer_labels(test_target)
    return train_x, train_target, test_x, test_target, num_classes


def build_30new_dataset_raw_split(args):
    train_x, train_target, test_x, test_target, num_classes = load_30newdata_raw_spilt(
        args.dataroot, args.dataset
    )

    train_target = transfer_labels(train_target)
    test_target = transfer_labels(test_target)
    return train_x, train_target, test_x, test_target, num_classes


def load_pretrained_model(args, model):
    checkpoint = torch.load(args.load_checkpoint_path, map_location=f"cuda:0")
    start_epoch = checkpoint["epoch"] + 1
    state_dict = checkpoint["state_dict"]

    for k in list(state_dict.keys()):
        if k.startswith("backbone.") and not k.startswith("backbone.fc."):
            state_dict[k[len("backbone.") :]] = state_dict[k]
        if k.startswith("backbone.") or k.startswith("fc."):
            del state_dict[k]

    if "transformer_enc.pos_encoder.pe" in state_dict:
        del state_dict["transformer_enc.pos_encoder.pe"]

    model_state_dict = model.state_dict()
    filtered_state_dict = {}

    for k in state_dict:
        if k in model_state_dict:
            if state_dict[k].shape == model_state_dict[k].shape:
                filtered_state_dict[k] = state_dict[k]

    msg = model.load_state_dict(filtered_state_dict, strict=False)
    return model


# def getInteSet(_data_trainset):
#     orig_size = _data_trainset.shape[-1]
#     new_size = 512
#     x_old = np.linspace(0, 1, orig_size)
#     x_new = np.linspace(0, 1, new_size)
#     _data_trainset = np.array([[interp1d(x_old, sample, kind='linear', axis=-1)(x_new)] for sample in _data_trainset])
#     return _data_trainset


def evaluate_model(args, val_loader, models, index_raw=None):
    val_loss = 0.0
    val_pred_probs = []
    real_labels = []
    total_samples = 0

    for m in models:
        m.eval()

    with torch.no_grad():
        for data, _rockt, target in val_loader:
            B = target.size(0)

            batch_probs_list = []
            for m_idx, m in enumerate(models):
                logits, loss = m(data, target, _rockt, index_raw)

                val_loss += loss.item() * B
                probs = torch.nn.functional.softmax(logits, dim=-1)
                batch_probs_list.append(probs.unsqueeze(0))

            ensemble_probs = torch.cat(batch_probs_list, dim=0).mean(dim=0)

            val_pred_probs.append(ensemble_probs.cpu().numpy())
            real_labels.append(target.cpu().numpy())
            total_samples += B

    val_pred_probs = np.concatenate(val_pred_probs)
    real_labels = np.concatenate(real_labels)
    val_pred_labels = np.argmax(val_pred_probs, axis=1)

    return val_loss / total_samples, accuracy_score(real_labels, val_pred_labels)


class New30Dataset(data.Dataset):
    def __init__(self, dataset, target):
        self.dataset = dataset.permute(0, 2, 1)  # (num_size, num_dimensions, series_length)
        self.target = target

    def __getitem__(self, index):
        return self.dataset[index], self.target[index]

    def __len__(self):
        return len(self.target)


class EarlyStopping:
    def __init__(self, patience=16, delta=0, best_score=None):
        self.patience = patience
        self.counter = 0
        self.best_score = best_score
        self.early_stop = False
        self.score_max = -np.Inf
        self.delta = delta

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif score <= self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


def dump_json_to(obj, fpath, indent=2, ensure_ascii=False, **kwconfig):
    """The helper for dumping json into the given file path"""
    with open(fpath, "w") as fout:
        json.dump(obj, fout, indent=indent, ensure_ascii=ensure_ascii, **kwconfig)


class AverageMeter(object):
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0

    def synchronize_between_processes(self):
        """Warning: does not synchronize the current value (i.e., self.val)!"""
        if not is_dist_avail_and_initialized():
            return

        t = torch.tensor([self.sum, self.count], dtype=torch.float64, device="cuda")
        dist.barrier()
        dist.all_reduce(t)
        t = t.tolist()
        self.sum = t[0]
        self.count = t[1]
        self.avg = self.sum / self.count if self.count > 0 else 0


def is_dist_avail_and_initialized():
    """Check if distributed training is available and initialized."""
    return True if dist.is_available() and dist.is_initialized() else False


@torch.no_grad()
def concat_all_gather(x: torch.Tensor):
    """Performs all_gather operation on the provided tensors. Warning: torch.distributed.all_gather has no gradient."""
    world_size = dist.get_world_size() if is_dist_avail_and_initialized() else 1
    if world_size > 1:
        tensors_gather = [torch.ones_like(x) for _ in range(world_size)]
        dist.all_gather(tensors_gather, x, async_op=False)
        x = torch.cat(tensors_gather, dim=0)

    return x


def save_config(config):
    """Save arguments to a file.

    Parameters:
        config (argparse.Namespace): arguments

    Returns:
        str: saved arguments in text format
    """
    save_path = os.path.join(config.output_dir, "config.txt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    dump_json_to(vars(config), save_path)
    print("save config path:", save_path)


def save_model_architecture(config, model: torch.nn.Module):
    """Save model architecture to a file.

    Parameters:
        config (argparse.Namespace): arguments
        model (nn.Module): model

    Returns:
        str: saved model architecture in text format
    """
    num_params = sum(p.numel() for p in model.parameters())
    save_path = os.path.join(config.output_dir, "architecture.txt")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print("save architecture path:", save_path)

    message = str(model) + f"\nNumber of parameters: {num_params}\n"
    with open(save_path, "w") as f:
        f.write(message)

    return message


def get_scheduler(config, optimizer):
    """Return a scheduler.

    Parameters:
        config (argparse.Namespace): arguments
        optimizer (torch.optim.Optimizer): optimizer

    Returns:
        torch.optim.lr_scheduler: a scheduler
    """
    if config.scheduler == "step":
        scheduler = StepLRScheduler(
            optimizer,
            decay_t=config.decay_epochs,
            decay_rate=config.lr_decay_factor,
            warmup_t=config.warmup_epochs,
            warmup_lr_init=config.warmup_lr,
        )
    elif config.scheduler == "plateau":
        scheduler = PlateauLRScheduler(
            optimizer,
            decay_rate=config.lr_decay_factor,
            patience_t=config.patience_epochs,
            verbose=False,
            threshold=1e-4,
            cooldown_t=0,
            mode="max",
            warmup_t=config.warmup_epochs,
            warmup_lr_init=config.warmup_lr,
            lr_min=config.min_lr,
        )
    elif config.scheduler == "cosine":
        factor = 1.0 if config.t_in_epochs else config.iters_per_epoch

        print(", factor = ", factor)
        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=(config.num_epochs - config.warmup_epochs) * factor,
            lr_min=config.min_lr,
            warmup_t=config.warmup_epochs * factor,
            warmup_lr_init=config.warmup_lr,
            warmup_prefix=True,
            t_in_epochs=config.t_in_epochs,
        )
    else:
        raise NotImplementedError(f"Scheduler `{config.scheduler}` is not found!")

    return scheduler


def normalize_per_series(data, norm="norm"):
    if norm == "no-norm":
        return data
    print("norm = ", norm)
    print("Norm inpu data.shape = ", data.shape)
    std_ = data.std(axis=2, keepdims=True)
    std_[std_ == 0] = 1.0
    return (data - data.mean(axis=2, keepdims=True)) / std_


def getInteSet(_data_trainset, resize="512"):
    if resize == "raw":
        return _data_trainset
    orig_size = _data_trainset.shape[-1]
    new_size = 512
    x_old = np.linspace(0, 1, orig_size)
    x_new = np.linspace(0, 1, new_size)
    _data_trainset = np.array(
        [[interp1d(x_old, sample, kind="linear", axis=-1)(x_new)] for sample in _data_trainset]
    )
    return _data_trainset


def set_seed_all(seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PSGQueryGPU(BaseEstimator, TransformerMixin):

    # Enable only for comparisons with historical nondeterministic runs.
    legacy_random_state = False

    def __init__(
        self,
        n_kernels=12000,
        batch_size=256,
        device="cuda",
        random_state=42,
        type_backbone="minirocket",
        zero_shot_models=None,
    ):
        self.n_kernels = n_kernels
        self.batch_size = batch_size
        self.device = device
        self.random_state = random_state
        self.is_fitted = False

        self.mrf_raw = None
        self.mrf_ds2 = None
        self.mrf_ds4 = None

        if zero_shot_models is not None:
            self.mrf_raw = zero_shot_models[0]
            self.mrf_ds2 = zero_shot_models[1]
            self.mrf_ds4 = zero_shot_models[2]

        self.type_backbone = type_backbone

    def _ensure_min_length_torch(self, X_tensor, min_len=9):
        L = X_tensor.shape[-1]
        if L < min_len:
            pad_size = min_len - L
            return F.pad(X_tensor, (0, pad_size), mode="constant", value=0)
        return X_tensor

    def _extract_psg_features_torch(self, X_tensor):
        N, C, L = X_tensor.shape
        envelope = F.avg_pool1d(
            torch.abs(X_tensor), kernel_size=min(11, L), stride=1, padding=min(11, L) // 2
        )
        f_env_max = torch.max(envelope, dim=-1)[0]
        diff = torch.diff(X_tensor, dim=-1)
        turning_points = ((diff[:, :, 1:] * diff[:, :, :-1]) < 0).float().mean(dim=-1)
        f_peak_pos = torch.argmax(torch.abs(X_tensor), dim=-1).float() / L
        return torch.cat([f_env_max, turning_points, f_peak_pos], dim=1)

    def fit(self, X, y=None):
        if self.mrf_raw is not None:
            self.is_fitted = True
            return self

        N, C, L = X.shape
        fit_size = min(N, 1024)
        X_fit = torch.from_numpy(X[:fit_size]).float().to(self.device)

        if self.type_backbone == "minirocket":

            # Pass the seed explicitly: MiniRocket.fit otherwise reseeds NumPy from OS entropy.

            #

            _rs = None if getattr(self, "legacy_random_state", False) else self.random_state
            self.mrf_raw = MiniRocketFeatures(
                c_in=C, seq_len=max(L, 9), num_features=self.n_kernels // 2, random_state=_rs
            ).to(self.device)
            self.mrf_ds2 = MiniRocketFeatures(
                c_in=C, seq_len=max(L // 2, 9), num_features=self.n_kernels // 4, random_state=_rs
            ).to(self.device)
            self.mrf_ds4 = MiniRocketFeatures(
                c_in=C, seq_len=max(L // 4, 9), num_features=self.n_kernels // 4, random_state=_rs
            ).to(self.device)

        if self.type_backbone == "multirocket":

            self.mrf_raw = MultiRocketFeaturesPlus(
                c_in=C, seq_len=max(L, 11), num_features=6000
            ).to(self.device)
            self.mrf_ds2 = MultiRocketFeaturesPlus(
                c_in=C, seq_len=max(L // 2, 11), num_features=3000
            ).to(self.device)
            self.mrf_ds4 = MultiRocketFeaturesPlus(
                c_in=C, seq_len=max(L // 4, 11), num_features=3000
            ).to(self.device)

        self.mrf_raw.fit(self._ensure_min_length_torch(X_fit))
        self.mrf_ds2.fit(self._ensure_min_length_torch(F.avg_pool1d(X_fit, 2, 2)))
        self.mrf_ds4.fit(self._ensure_min_length_torch(F.avg_pool1d(X_fit, 4, 4)))

        self.is_fitted = True
        return self

    def transform(self, X):
        if not self.is_fitted:
            raise RuntimeError("Transformer has not been fitted yet.")

        X_tensor_cpu = torch.from_numpy(X).float()
        loader = DataLoader(TensorDataset(X_tensor_cpu), batch_size=self.batch_size, shuffle=False)

        all_f_raw, all_f_ds2, all_f_ds4, all_f_psg, all_f_gated = [], [], [], [], []

        self.mrf_raw.eval()
        self.mrf_ds2.eval()
        self.mrf_ds4.eval()

        with torch.no_grad():
            for batch in loader:
                x_batch = batch[0].to(self.device)  # (B, C, L)

                f_raw = self.mrf_raw(self._ensure_min_length_torch(x_batch))

                x_ds2 = F.avg_pool1d(x_batch, 2, 2)
                f_ds2 = self.mrf_ds2(self._ensure_min_length_torch(x_ds2))

                x_ds4 = F.avg_pool1d(x_batch, 4, 4)
                f_ds4 = self.mrf_ds4(self._ensure_min_length_torch(x_ds4))

                f_psg = self._extract_psg_features_torch(x_batch)

                gating_signal = torch.tanh(f_psg[:, 1:2])
                f_gated = f_ds4[:, : min(500, f_ds4.shape[1])] * gating_signal

                all_f_raw.append(f_raw)
                all_f_ds2.append(f_ds2)
                all_f_ds4.append(f_ds4)
                all_f_psg.append(f_psg)
                all_f_gated.append(f_gated)

        return [
            torch.cat(all_f_raw, dim=0),
            torch.cat(all_f_ds2, dim=0),
            torch.cat(all_f_ds4, dim=0),
            torch.cat(all_f_psg, dim=0),
            torch.cat(all_f_gated, dim=0),
        ]

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


def create_memmap_dataset(
    dataloader,
    save_path_data,
    save_path_label,
    seq_len=512,
    min_class_samples=50,
    max_class_samples=1000,
    target_total_size=500000,
    sampling_strategy="balanced",
    temperature=0.5,
):
    if os.path.exists(save_path_data) and os.path.exists(save_path_label):
        return -1, -1

    print("First pass: Counting label distributions...")
    label_counts = {}
    total_raw_count = 0
    for _, y in dataloader:
        y_np = y.numpy() if isinstance(y, torch.Tensor) else y
        total_raw_count += len(y_np)
        for l in y_np:
            label_counts[l] = label_counts.get(l, 0) + 1

    filtered_classes = [
        c for c in sorted(label_counts.keys()) if label_counts[c] >= min_class_samples
    ]

    per_class_quota = {}
    if sampling_strategy == "balanced":
        base = target_total_size // len(filtered_classes)
        for c in filtered_classes:
            per_class_quota[c] = min(label_counts[c], max_class_samples, base)
    elif sampling_strategy == "cap" or sampling_strategy == "diversity":
        for c in filtered_classes:
            per_class_quota[c] = min(label_counts[c], max_class_samples)
    elif sampling_strategy == "temperature":
        counts = np.array([label_counts[c] for c in filtered_classes])
        probs = (counts**temperature) / (counts**temperature).sum()
        quotas = (probs * target_total_size).astype(int)
        for i, c in enumerate(filtered_classes):
            per_class_quota[c] = min(
                label_counts[c], max_class_samples, max(quotas[i], min_class_samples)
            )

    diff = target_total_size - sum(per_class_quota.values())
    if diff != 0:
        adj_classes = [
            c
            for c in filtered_classes
            if (diff > 0 and per_class_quota[c] < min(label_counts[c], max_class_samples))
            or (diff < 0 and per_class_quota[c] > min_class_samples)
        ]
        while diff != 0 and adj_classes:
            step = 1 if diff > 0 else -1
            for c in adj_classes:
                if diff == 0:
                    break
                per_class_quota[c] += step
                diff -= step
            adj_classes = [
                c
                for c in filtered_classes
                if (diff > 0 and per_class_quota[c] < min(label_counts[c], max_class_samples))
                or (diff < 0 and per_class_quota[c] > min_class_samples)
            ]

    final_total = sum(per_class_quota.values())
    valid_classes = [c for c in filtered_classes if per_class_quota[c] > 0]
    label_map = {c: i for i, c in enumerate(valid_classes)}

    data_mm = np.memmap(save_path_data, dtype="float32", mode="w+", shape=(final_total, 1, seq_len))
    label_mm = np.memmap(save_path_label, dtype="int32", mode="w+", shape=(final_total,))

    print(f"Second pass: Collecting samples (Target total: {final_total})")
    buffer_multiplier = 2.5 if sampling_strategy == "diversity" else 1.1
    class_buffers = {c: [] for c in valid_classes}
    finished = set()

    for x, y in dataloader:
        if len(finished) == len(valid_classes):
            break
        x_np, y_np = (v.numpy() if isinstance(v, torch.Tensor) else v for v in (x, y))
        for i in range(len(y_np)):
            c = y_np[i]
            if c in class_buffers and c not in finished:
                if len(class_buffers[c]) < int(per_class_quota[c] * buffer_multiplier):
                    class_buffers[c].append(x_np[i])
                else:
                    finished.add(c)

    print("Selecting samples with Optimization (PCA + MiniBatchKMeans)...")
    curr_idx = 0
    for c in valid_classes:
        data = np.array(class_buffers[c])
        quota = per_class_quota[c]

        if len(data) <= quota:
            selected = data
        elif sampling_strategy == "diversity":
            X = data.reshape(len(data), -1)

            n_comp = min(32, X.shape[0], X.shape[1])
            pca = PCA(n_components=n_comp, random_state=0)
            X_reduced = pca.fit_transform(X)

            kmeans = MiniBatchKMeans(
                n_clusters=quota,
                batch_size=min(2048, len(data)),
                n_init=1,
                max_iter=50,
                random_state=0,
            )
            kmeans.fit(X_reduced)

            selected_indices = []
            centers = kmeans.cluster_centers_
            for center in centers:
                dist = np.linalg.norm(X_reduced - center, axis=1)
                selected_indices.append(np.argmin(dist))

            selected_indices = list(set(selected_indices))
            if len(selected_indices) < quota:
                remaining = list(set(range(len(data))) - set(selected_indices))
                selected_indices.extend(random.sample(remaining, quota - len(selected_indices)))

            selected = data[selected_indices]
        else:
            indices = np.random.choice(len(data), quota, replace=False)
            selected = data[indices]

        actual_len = min(len(selected), final_total - curr_idx)
        data_mm[curr_idx : curr_idx + actual_len] = selected[:actual_len]
        label_mm[curr_idx : curr_idx + actual_len] = label_map[c]
        curr_idx += actual_len
        class_buffers[c] = []

    data_mm.flush()
    label_mm.flush()
    del data_mm, label_mm
    gc.collect()

    print(f"Success! Memmap stored at {save_path_data}")
    return final_total, len(valid_classes)


class RAGIndex:
    def __init__(self, index, labels, embeddings=None, metric_type="IP"):
        self.index = index
        self.labels = labels
        self.embeddings = embeddings
        self.metric_type = metric_type  # 'IP' or 'L2'


def batch_psg_rocket_transform(psg_rocket, data, batch_size=2048, dtype=np.float32):

    N = data.shape[0]

    for i in range(0, N, batch_size):
        batch = data[i : i + batch_size]
        feat = psg_rocket.transform(batch)

        yield [_feat.astype(dtype) for _feat in feat]


@torch.no_grad()
def build_unishape_embedding_stream(
    psg_rocket, model, mmap_path, N, batch_size=2048, device="cuda"
):

    data = np.memmap(mmap_path, dtype="float32", mode="r", shape=(N, 1, 512))

    embeddings = []

    for i in range(0, N, batch_size):

        batch = data[i : i + batch_size]

        rocket_feat = psg_rocket.transform(batch)

        rocket_feat = [torch.from_numpy(t.copy()).float().to(device) for t in rocket_feat]

        raw = torch.from_numpy(batch.copy()).float().to(device)

        emb = model(x=raw, minirocket_features=rocket_feat)

        embeddings.append(emb.cpu().half())

    return torch.cat(embeddings)


@torch.no_grad()
def build_faiss_stream(
    psg_rocket,
    model,
    data_path,
    dim=128,
    batch_size=8192,
    device="cuda",
    index_type="IVFPQ",
    metric="COSINE",
    nlist=1024,
    gpu_id=1,
    norm_d="no-norm",
):
    start_t = time.time()

    # model = model.to(device).eval()

    if isinstance(model, (list, tuple)):
        models = [m.to(device).eval() for m in model]
    else:
        models = [model.to(device).eval()]

    res = faiss.StandardGpuResources()

    file_size = os.path.getsize(data_path)
    actual_N = file_size // (4 * 1 * 512)

    N = actual_N

    data = np.memmap(data_path, dtype="float32", mode="r", shape=(actual_N, 1, 512))

    data = normalize_per_series(data, norm=norm_d)

    print(f"KB data loaded with shape: {data.shape}")
    print("KB data normalized per series.")

    source_embeddings_torch = torch.empty((N, dim), device="cpu", pin_memory=True)

    is_cosine = metric == "COSINE"

    for i in range(0, N, batch_size):
        end_idx = min(i + batch_size, N)
        batch_np = data[i:end_idx]

        raw = torch.from_numpy(batch_np).to(device, non_blocking=True)

        rocket_feat = psg_rocket.transform(batch_np)

        # emb = model(x=raw, m_features=rocket_feat)

        emb_list = []
        for m in models:
            emb_m = m(x=raw, m_features=rocket_feat)
            emb_list.append(emb_m)

        emb = torch.stack(emb_list, dim=0).mean(dim=0)

        if is_cosine:
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)

        source_embeddings_torch[i:end_idx].copy_(emb, non_blocking=True)

        if i % (batch_size * 10) == 0:
            print(f"Schedule: {end_idx}/{N} | Time: {time.time()-start_t:.1f}s")

    torch.cuda.synchronize()
    source_embeddings_np = source_embeddings_torch.numpy()

    if is_cosine or metric == "IP":
        faiss_metric = faiss.METRIC_INNER_PRODUCT
        quantizer = faiss.IndexFlatIP(dim)
    else:
        faiss_metric = faiss.METRIC_L2
        quantizer = faiss.IndexFlatL2(dim)

    if index_type == "IVFPQ":
        cpu_index = faiss.IndexIVFPQ(quantizer, dim, nlist, 16, 8)
    elif index_type == "IVF":
        cpu_index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss_metric)
    elif index_type == "HNSW":
        cpu_index = faiss.IndexHNSWFlat(dim, 32, faiss_metric)
    else:
        cpu_index = faiss.IndexFlatIP(dim) if is_cosine else faiss.IndexFlatL2(dim)

    gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, cpu_index)

    if not gpu_index.is_trained:
        train_num = min(164000, N)
        gpu_index.train(source_embeddings_np[:train_num])

    gpu_index.add(source_embeddings_np)

    total_time = time.time() - start_t

    return RAGIndex(gpu_index, None, source_embeddings_np, metric)


def filter_source_data(source_datas_np, source_labels_np, min_class_samples=100):
    classes, counts = np.unique(source_labels_np, return_counts=True)
    valid_classes = classes[counts >= min_class_samples]

    mask = np.isin(source_labels_np, valid_classes)
    filtered_datas = source_datas_np[mask]
    filtered_labels = source_labels_np[mask]

    label_map = {old: new for new, old in enumerate(valid_classes)}
    remapped_labels = np.array([label_map[l] for l in filtered_labels])

    num_classes = len(valid_classes)
    return filtered_datas, remapped_labels, num_classes


def zero_feature_extraction(val_loader, models, index_raw):
    val_pred_embeds = []
    real_labels = []

    for data, _rk, target in val_loader:
        with torch.no_grad():
            val_pred = models[0](data, target, _rk, index_raw, fusion_mode="concat")
            val_pred_embeds.append(val_pred.cpu().numpy())
            real_labels.append(target.cpu().numpy())

    val_pred_embeds = np.concatenate(val_pred_embeds)
    real_labels = np.concatenate(real_labels)
    return val_pred_embeds, real_labels


class UCRDataset(data.Dataset):
    def __init__(self, dataset, m_feat, target):
        if dataset.shape[1] != 1:
            dataset = dataset.permute(0, 2, 1)

        self.dataset = dataset
        self.target = target

        self.m_raw = m_feat[0].clone().detach().float()
        self.m_ds2 = m_feat[1].clone().detach().float()
        self.m_ds4 = m_feat[2].clone().detach().float()
        self.m_psg = m_feat[3].clone().detach().float()
        self.m_gated = m_feat[4].clone().detach().float()

    def __getitem__(self, index):
        x = self.dataset[index]

        rocket = [
            self.m_raw[index],
            self.m_ds2[index],
            self.m_ds4[index],
            self.m_psg[index],
            self.m_gated[index],
        ]

        y = self.target[index]

        return x, rocket, y

    def __len__(self):
        return len(self.target)
