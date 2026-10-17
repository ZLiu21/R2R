"""Utilities for static batches, vectorized interpolation, deferred evaluation, and float32 feature caches.

Batch order and float64 loss accumulation follow the original implementations.
Deferred evaluation changes when the test set is evaluated.
"""

import os
import json
import time
import shutil
import hashlib

import numpy as np
import torch
import faiss
from scipy.interpolate import interp1d
from sklearn.metrics import accuracy_score

from utils.util import normalize_per_series, RAGIndex, PSGQueryGPU


#

#


# Keep the deterministic implementation as a compatibility alias.
PSGQueryGPUSeeded = PSGQueryGPU


class PSGQueryGPULegacyRandom(PSGQueryGPU):
    """Reproduce legacy MiniRocket initialization without passing random_state.

    Use only for historical comparisons; initialization is nondeterministic.
    MultiRocket and UniShape branches are unaffected.
    """

    legacy_random_state = True


def getInteSet_fast(_data_trainset, resize="512"):
    """Vectorized linear interpolation matching utils.util.getInteSet.

    Interpolate the entire array along the last axis, preserving output shape and dtype.
    """
    if resize == "raw":
        return _data_trainset

    orig_size = _data_trainset.shape[-1]
    new_size = 512
    x_old = np.linspace(0, 1, orig_size)
    x_new = np.linspace(0, 1, new_size)

    out = interp1d(x_old, _data_trainset, kind="linear", axis=-1)(x_new)

    # Match the singleton axis inserted by the original nested-list implementation.
    return out[:, None, ...]


def make_static_batches(ucr_dataset, batch_size):
    """Precompute UCRDataset batches with shuffle=False and drop_last=False.

    Dimension-zero views preserve the original sample order without repeated collation.
    """
    dataset = ucr_dataset.dataset
    # Match the contiguous layout produced by DataLoader collation.
    if not dataset.is_contiguous():

        dataset = dataset.contiguous()
        ucr_dataset.dataset = dataset

    feats = [
        ucr_dataset.m_raw,
        ucr_dataset.m_ds2,
        ucr_dataset.m_ds4,
        ucr_dataset.m_psg,
        ucr_dataset.m_gated,
    ]
    target = ucr_dataset.target

    n = target.shape[0]
    batches = []
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        batches.append(
            (
                dataset[i:j],
                [f[i:j] for f in feats],
                target[i:j],
            )
        )
    return batches


@torch.no_grad()
def evaluate_model_fast(args, batches, models, index_raw=None):
    """Evaluate static batches using ordered float64 loss accumulation.

    Accumulate losses on the GPU and synchronize once per evaluation.
    Keep NumPy prediction averaging and argmax tie handling.
    """
    for m in models:
        m.eval()

    device = batches[0][2].device if batches else torch.device("cpu")
    val_loss_t = torch.zeros((), dtype=torch.float64, device=device)
    val_pred_probs = []
    real_labels = []
    total_samples = 0

    for data, _rockt, target in batches:
        B = target.size(0)

        batch_probs_list = []
        for m in models:
            logits, loss = m(data, target, _rockt, index_raw)

            val_loss_t += loss.detach().double() * B
            probs = torch.nn.functional.softmax(logits, dim=-1)
            batch_probs_list.append(probs.unsqueeze(0))

        ensemble_probs = torch.cat(batch_probs_list, dim=0).mean(dim=0)

        val_pred_probs.append(ensemble_probs.cpu().numpy())
        real_labels.append(target.cpu().numpy())
        total_samples += B

    val_pred_probs = np.concatenate(val_pred_probs)
    real_labels = np.concatenate(real_labels)
    val_pred_labels = np.argmax(val_pred_probs, axis=1)

    return val_loss_t.item() / total_samples, accuracy_score(real_labels, val_pred_labels)


def snapshot_state(models, buffers=None, device="cpu"):
    """Copy ensemble state dictionaries into reusable checkpoint buffers."""
    if buffers is None:
        buffers = [
            {k: v.detach().to(device, copy=True) for k, v in m.state_dict().items()} for m in models
        ]
        return buffers

    for buf, m in zip(buffers, models):
        sd = m.state_dict()
        for k, v in sd.items():
            buf[k].copy_(v.detach(), non_blocking=False)
    return buffers


def restore_state(models, buffers):
    if buffers is None:
        return
    for m, buf in zip(models, buffers):
        m.load_state_dict(buf)


def make_cache_key(payload):
    """Hash a configuration dictionary into a stable cache key."""
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]


def _feat_paths(cache_dir, prefix, k=5):
    return [os.path.join(cache_dir, "{}_f{}.npy".format(prefix, i)) for i in range(k)]


def psg_transform_cached(psg_m, X, cache_dir, prefix, enabled=True, device=None):
    """Cache deterministic PSGQueryGPU.transform outputs as float32 arrays.

    Always fit the encoder first: fitting consumes RNG state needed by later model
    initialization. Return (features, paths).
    """
    paths = _feat_paths(cache_dir, prefix)
    dev = device if device is not None else psg_m.device

    if enabled and all(os.path.exists(p) for p in paths):
        try:
            feats = [torch.from_numpy(np.load(p)).float().to(dev) for p in paths]
            print("[cache] hit  query-feature cache: {}".format(prefix))
            return feats, paths
        except Exception as e:
            print("[cache] query-feature cache broken ({}), recompute.".format(e))

    feats = psg_m.transform(X)

    if enabled:
        os.makedirs(cache_dir, exist_ok=True)
        for p, f in zip(paths, feats):
            np.save(p, f.detach().cpu().numpy())
        print("[cache] save query-feature cache: {}".format(prefix))
    return feats, paths


class KBFeatCache:
    """Cache five groups of fixed-encoder knowledge-base features as float32 memmaps.

    Features are inputs to m_projection and can be reused across index rebuilds
    with the same dataset, seed, encoder, query length, and normalization settings.
    """

    def __init__(self, cache_dir, prefix, enabled=True, max_gb=24.0):
        self.cache_dir = cache_dir
        self.prefix = prefix
        self.enabled = enabled
        self.max_gb = max_gb
        self.meta_path = os.path.join(cache_dir, "{}_meta.json".format(prefix))
        self.paths = _feat_paths(cache_dir, prefix)
        self._writers = None
        self._readers = None
        self._dims = None
        self._n = None

    def is_ready(self, n):
        if not self.enabled or not os.path.exists(self.meta_path):
            return False
        try:
            with open(self.meta_path, "r") as f:
                meta = json.load(f)
        except Exception:
            return False
        if meta.get("n") != int(n) or not meta.get("complete", False):
            return False
        return all(os.path.exists(p) for p in self.paths)

    def open_read(self):
        if self._readers is None:
            self._readers = [np.load(p, mmap_mode="r") for p in self.paths]
        return self._readers

    def read_batch(self, i0, i1, device):
        readers = self.open_read()
        return [
            torch.from_numpy(np.ascontiguousarray(r[i0:i1])).to(device, non_blocking=True)
            for r in readers
        ]

    def plan_write(self, n, dims):
        """Estimate cache size and return whether disk caching should begin."""
        if not self.enabled:
            return False
        total_gb = float(n) * float(sum(dims)) * 4.0 / (1024**3)
        if total_gb > self.max_gb:
            print(
                "[cache] KB feature cache skipped: need {:.1f} GB > limit {:.1f} GB".format(
                    total_gb, self.max_gb
                )
            )
            self.enabled = False
            return False
        os.makedirs(self.cache_dir, exist_ok=True)
        self._dims = list(dims)
        self._n = int(n)
        self._writers = [
            np.lib.format.open_memmap(p, mode="w+", dtype=np.float32, shape=(int(n), int(d)))
            for p, d in zip(self.paths, dims)
        ]
        print("[cache] KB feature cache writing {:.1f} GB -> {}".format(total_gb, self.cache_dir))
        return True

    def write_batch(self, i0, i1, feats):
        if self._writers is None:
            return
        for w, f in zip(self._writers, feats):
            w[i0:i1] = f.detach().cpu().numpy()

    def finalize(self):
        if self._writers is None:
            return
        for w in self._writers:
            w.flush()
        self._writers = None
        with open(self.meta_path, "w") as f:
            json.dump({"n": self._n, "dims": self._dims, "complete": True}, f)
        print("[cache] KB feature cache ready: {}".format(self.prefix))

    def close(self):
        self._readers = None
        self._writers = None


def purge_cache_dir(cache_dir, keep=False):
    """Remove the run cache directory after processing a dataset unless retained."""
    if keep:
        print("[cache] keep cache dir: {}".format(cache_dir))
        return
    if cache_dir and os.path.isdir(cache_dir):
        try:
            shutil.rmtree(cache_dir)
            print("[cache] purged cache dir: {}".format(cache_dir))
            parent = os.path.dirname(os.path.normpath(cache_dir))
            if os.path.isdir(parent) and not os.listdir(parent):
                os.rmdir(parent)
        except Exception as e:
            print("[cache] purge failed ({}): {}".format(cache_dir, e))


@torch.no_grad()
def build_faiss_stream_cached(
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
    kb_cache=None,
):
    """Build a FAISS index with optional fixed-encoder feature caching.

    Projection, FAISS training, and index construction follow utils.util.build_faiss_stream.
    """
    start_t = time.time()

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

    use_cache = (kb_cache is not None) and kb_cache.enabled
    cache_hit = use_cache and kb_cache.is_ready(N)
    writing = False
    if cache_hit:
        print("[cache] hit  KB feature cache: {}".format(kb_cache.prefix))

    for i in range(0, N, batch_size):
        end_idx = min(i + batch_size, N)
        batch_np = data[i:end_idx]

        raw = torch.from_numpy(batch_np).to(device, non_blocking=True)

        if cache_hit:
            rocket_feat = kb_cache.read_batch(i, end_idx, device)
        else:
            rocket_feat = psg_rocket.transform(batch_np)
            if use_cache and not writing:
                writing = kb_cache.plan_write(N, [f.shape[1] for f in rocket_feat])
            if writing:
                kb_cache.write_batch(i, end_idx, rocket_feat)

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

    if writing:
        kb_cache.finalize()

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

    print("[faiss] index built in {:.1f}s".format(time.time() - start_t))

    return RAGIndex(gpu_index, None, source_embeddings_np, metric)
