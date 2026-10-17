"""R2R + UniShape on the 10 UEA multivariate datasets (linear channel adapter).

Model (``LinearChannelCombiner`` and ``UniShapeMVR2R`` in ``models/r2r_mv_models.py``):
  * A trainable linear channel adapter maps the d input channels to d_new = 10 mixed
    channels (``NEW_NUM_CHANNELS``). The univariate UniShape backbone encodes every mixed
    channel, and the d_new class tokens are concatenated and projected to one embedding.
  * The R2R branch embeds each series with a frozen query encoder, retrieves knowledge
    from the knowledge base, and fuses the query features and the retrieved knowledge
    with the UniShape embedding. The adapter and the UniShape backbone are fine-tuned.
  * Two independently initialized models are trained (``--ensemble_num_model 2``), each
    with its own seed offset and learning rate; their softmax outputs are averaged at
    evaluation time.

The dataset-specific settings (query encoder, psg_fusion_norm, rag_length, rag_process
and batch size) are served from the static tables below, which play the same role as
the UniShape tables of ``utils/tsfms_para.py`` in ``main_r2r_finetune_unishape.py``.
These settings were selected on a validation subset held out from each dataset's default
training set and then fixed; the final models are trained on the full training set.

Test accuracy and training time are appended to result/<save_path>.
"""

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.r2r_mv_models import UniShapeMVR2R
from utils.uea_mv_utils import (
    LARGE_UEA_DATASETS,
    UEA10_DATASETS,
    MVDataset,
    build_query_extractor,
    evaluate_model_mv,
    fill_nan_mv,
    is_oom_error,
    load_uea_dataset,
    move_to_device,
    normalize_mv,
    resize_series_mv,
    save_uea_result,
)
from utils.util import build_faiss_stream, load_pretrained_model, set_seed_all

PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))

UNISHAPE_FINETUNE_CKPT = "./pretrained_model_ckpt/unishape_checkpoint_finetune.pth"
UNISHAPE_ZEROSHOT_CKPT = "./pretrained_model_ckpt/unishape_checkpoint_zeroshot.pth"

# Frozen R2R query encoder per dataset: "minirocket", "multirocket", or "unishape" (the
# UniShape zero-shot checkpoint). The fine-tuned classification backbone is always UniShape.
UEA10_QUERY_ENCODER = {
    "CharacterTrajectories": "minirocket",
    "DuckDuckGeese": "multirocket",
    "EigenWorms": "multirocket",
    "FaceDetection": "unishape",
    "HandMovementDirection": "multirocket",
    "Handwriting": "multirocket",
    "MotorImagery": "multirocket",
    "NATOPS": "multirocket",
    "SelfRegulationSCP2": "minirocket",
    "SpokenArabicDigits": "unishape",
}

UEA10_PSG_FUSION_NORM = {
    "CharacterTrajectories": "LayerNorm",
    "DuckDuckGeese": "LayerNorm",
    "EigenWorms": "LayerNorm",
    "FaceDetection": "BatchNorm1d",
    "HandMovementDirection": "LayerNorm",
    "Handwriting": "BatchNorm1d",
    "MotorImagery": "LayerNorm",
    "NATOPS": "BatchNorm1d",
    "SelfRegulationSCP2": "LayerNorm",
    "SpokenArabicDigits": "BatchNorm1d",
}
UEA10_RAG_LENGTH = {
    "CharacterTrajectories": "raw",
    "DuckDuckGeese": "512",
    "EigenWorms": "512",
    "FaceDetection": "512",
    "HandMovementDirection": "raw",
    "Handwriting": "raw",
    "MotorImagery": "raw",
    "NATOPS": "512",
    "SelfRegulationSCP2": "512",
    "SpokenArabicDigits": "512",
}
UEA10_RAG_PROCESS = {
    "CharacterTrajectories": "nonorm",
    "DuckDuckGeese": "normq",
    "EigenWorms": "normall",
    "FaceDetection": "normq",
    "HandMovementDirection": "normall",
    "Handwriting": "normq",
    "MotorImagery": "nonorm",
    "NATOPS": "nonorm",
    "SelfRegulationSCP2": "normall",
    "SpokenArabicDigits": "normq",
}
UEA10_BATCH_SIZE = {
    "CharacterTrajectories": 128,
    "DuckDuckGeese": 50,
    "EigenWorms": 32,
    "FaceDetection": 32,
    "HandMovementDirection": 32,
    "Handwriting": 32,
    "MotorImagery": 64,
    "NATOPS": 64,
    "SelfRegulationSCP2": 32,
    "SpokenArabicDigits": 128,
}

RAG_PROCESS_MAP = {
    "normq": ("norm", "no-norm"),
    "normall": ("norm", "norm"),
    "nonorm": ("no-norm", "no-norm"),
}

# Settings of the reported runs; they are fixed here instead of being exposed as flags.
# UniShapeMVR2R also supports a plain adapter + UniShape branch (no retrieval), but this
# entry point always runs R2R.
MODE = "r2r"
NEW_NUM_CHANNELS = 10  # d_new of the linear channel adapter
SEQ_LEN = 512  # all series are resized to this length
LARGE_EPOCH = 150  # max epochs for the large / slow datasets
EVAL_EVERY = 5  # run model selection every k epochs
EARLY_STOP_PATIENCE = 20  # stop after this many evaluations without improvement
EVAL_BATCH_SIZE = 64
GPU_DATA_LIMIT_GB = 1.5  # datasets larger than this stay on CPU and stream to the GPU
OOM_BATCH_RETRIES = 2  # retries with a halved batch size after an OOM
AMP = 1  # bfloat16 autocast
SMOOTH_RATIO = 0.0
SHAPE_RATIO = 0.6
SCALE_LEN = 5
RAG_START_EPOCH = 50  # first epoch at which the faiss index is built
RAG_EPOCH = 100  # index rebuild period


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--random_seed", type=int, default=42, help="shuffle seed")

    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help="'all' or a comma separated list of UEA dataset names",
    )

    parser.add_argument(
        "--dataroot", type=str, default="./Multivariate_arff", help="Dataset archive root"
    )

    parser.add_argument("--in_channels", type=int, default=128)
    parser.add_argument("--window_emb_dim", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    # Number of independently initialized models whose softmax outputs are averaged.
    parser.add_argument("--ensemble_num_model", type=int, default=2)

    parser.add_argument("--weight_decay", type=float, default=0.05, help="weight decay")
    parser.add_argument("--epoch", type=int, default=300, help="training epoch")
    parser.add_argument("--cuda", type=str, default="cuda:0")

    parser.add_argument("--faiss_near_num", type=int, default=20, help="")

    parser.add_argument("--rag_type", type=str, default="IVFPQ", help="")
    parser.add_argument("--rag_metric", type=str, default="COSINE", help="IP, L2, COSINE")
    parser.add_argument("--rag_nlist", type=int, default=256, help="256, 1024")
    parser.add_argument("--rag_target_total_size", type=int, default=100000, help="100000")

    parser.add_argument(
        "--save_path",
        type=str,
        default="r2r_unishape_uea10.csv",
        help="path to save test accuracy",
    )

    parser.add_argument(
        "--source_dir",
        default=".",
        help="Parent of source_load_all_bal_N knowledge-base directories.",
    )
    parser.add_argument(
        "--zeroshot_checkpoint_path",
        default=UNISHAPE_ZEROSHOT_CKPT,
        help="Zero-shot checkpoint for the frozen UniShape query encoder.",
    )
    parser.add_argument(
        "--finetune_checkpoint_path",
        default=UNISHAPE_FINETUNE_CKPT,
        help="Pretrained checkpoint for the fine-tuned backbone.",
    )

    return parser.parse_args()


def resolve_dataset_config(dataset):
    """Return the per-dataset query encoder, projection norm, query length and norms."""
    return (
        UEA10_QUERY_ENCODER[dataset],
        UEA10_PSG_FUSION_NORM[dataset],
        UEA10_RAG_LENGTH[dataset],
        UEA10_RAG_PROCESS[dataset],
    )


def prepare_data(args, dataset):
    """Return resized backbone inputs, labels, and NaN-filled original-length series."""
    train_x, train_y, test_x, test_y, num_classes = load_uea_dataset(args.dataroot, dataset)
    train_raw, test_raw = fill_nan_mv(train_x), fill_nan_mv(test_x)
    train_512 = resize_series_mv(train_raw, args.seq_len)
    test_512 = resize_series_mv(test_raw, args.seq_len)
    return train_512, train_y, test_512, test_y, num_classes, train_raw, test_raw


def build_models(args, num_channels, num_classes, device, feat_dims):
    model_list, optimizer_list = [], []
    # Each ensemble member retains its original learning rate and seed offset.
    lr_list = [1e-4, 5e-5, 2e-4, 1e-3, 5e-4]
    use_r2r = args.mode == "r2r"
    for _i in range(args.ensemble_num_model):
        set_seed_all(args.random_seed + _i)
        kwargs = dict(
            series_size=args.seq_len,
            in_channels=args.in_channels,
            window_emb_dim=args.window_emb_dim,
            out_channels=num_classes,
            window_size=args.window_size,
            stride=args.stride,
            pre_training=False,
            shape_alpha=0.01,
            shape_ratio=args.shape_ratio,
            scale_len=args.scale_len,
            psg_fusion_norm=args.psg_fusion_norm,
            smooth_ratio=args.smooth_ratio,
            rag_feature_dim=128 * 2,
        )
        if use_r2r:
            kwargs.update(
                in_features_raw_m=feat_dims[0],
                in_features_ds2_m=feat_dims[1],
                in_features_ds4_m=feat_dims[2],
                in_features_psg_m=feat_dims[3],
                in_features_gated_m=feat_dims[4],
            )
        model = UniShapeMVR2R(
            config=args,
            num_channels=num_channels,
            new_num_channels=args.new_num_channels,
            use_r2r=use_r2r,
            **kwargs,
        )
        model = load_pretrained_model(args, model).to(device)
        model_list.append(model)
        optimizer_list.append(
            torch.optim.AdamW(
                model.parameters(), lr=lr_list[_i % len(lr_list)], weight_decay=args.weight_decay
            )
        )
    return model_list, optimizer_list


def run_dataset(args, dataset, device, batch_override=None):
    max_epoch = args.large_epoch if dataset in LARGE_UEA_DATASETS else args.epoch
    use_r2r = args.mode == "r2r"

    query_encoder, fusion_norm, rag_length, rag_process = resolve_dataset_config(dataset)

    args.psg_fusion_norm = fusion_norm
    args.rag_datanorm, args.rag_tsfm_datanorm = RAG_PROCESS_MAP[rag_process]

    print(
        f"\n{'=' * 70}\n[{args.mode}/{query_encoder}] dataset = {dataset} "
        f"| max epoch = {max_epoch}\n"
        f"psg_fusion_norm = {fusion_norm} | rag_length = {rag_length} | "
        f"rag_process = {rag_process} "
        f"(rag_datanorm={args.rag_datanorm}, rag_tsfm_datanorm={args.rag_tsfm_datanorm})\n"
        f"{'=' * 70}",
        flush=True,
    )
    set_seed_all(args.random_seed)

    (train_x, train_y, test_x, test_y, num_classes, train_raw, test_raw) = prepare_data(
        args, dataset
    )
    num_channels, seq_len = train_x.shape[1], train_x.shape[2]
    print(
        f"train {train_x.shape} | test {test_x.shape} | classes {num_classes} "
        f"| raw len {train_raw.shape[2]}",
        flush=True,
    )

    requested_batch_size = UEA10_BATCH_SIZE[dataset]
    args.active_batch_size = requested_batch_size
    batch_size = min(batch_override or requested_batch_size, train_x.shape[0])
    print(
        f"batch_size requested={requested_batch_size} effective={batch_size}",
        flush=True,
    )

    feat_dims, x_train_feat, x_test_feat, psg_q, psg_kb = None, None, None, None, None
    if use_r2r:
        if rag_length == "raw":
            q_train_src, q_test_src = train_raw, test_raw
        else:
            q_train_src, q_test_src = train_x, test_x
        query_len = q_train_src.shape[2]

        if query_encoder == "unishape" and query_len // 4 < 64:
            print(
                " < 64; the frozen UniShape query encoder cannot be built for this configuration.",
                flush=True,
            )
            return

        query_train = normalize_mv(q_train_src, args.rag_datanorm)
        query_test = normalize_mv(q_test_src, args.rag_datanorm)
        psg_q = build_query_extractor(
            query_encoder,
            device,
            args.random_seed,
            unishape_ckpt=args.zeroshot_checkpoint_path,
            seq_len=query_len,
            num_classes=num_classes,
        )
        x_train_feat = psg_q.fit_transform(query_train)
        x_test_feat = psg_q.transform(query_test)
        feat_dims = [f.shape[1] for f in x_train_feat]
        print(f"query feature dims = {feat_dims} (query_len={query_len})", flush=True)

        kb_path = os.path.join(
            args.source_dir,
            "source_load_all_bal_" + str(int(args.rag_target_total_size / 10000)),
            "source_data.dat",
        )
        if query_encoder in ("minirocket", "multirocket"):
            kb_n = os.path.getsize(kb_path) // (4 * 512)
            kb_head = np.array(
                np.memmap(kb_path, dtype="float32", mode="r", shape=(kb_n, 1, 512))[:1024]
            )
            psg_kb = build_query_extractor(
                query_encoder,
                device,
                args.random_seed,
                univariate=True,
                seq_len=512,
                num_classes=num_classes,
            )
            psg_kb.fit(normalize_mv(kb_head, args.rag_datanorm))
        elif rag_length == "raw":
            psg_kb = build_query_extractor(
                query_encoder,
                device,
                args.random_seed,
                univariate=True,
                unishape_ckpt=args.zeroshot_checkpoint_path,
                seq_len=512,
                num_classes=num_classes,
            )
        else:
            psg_kb = psg_q

    model_train = normalize_mv(train_x, args.rag_tsfm_datanorm)
    model_test = normalize_mv(test_x, args.rag_tsfm_datanorm)

    data_bytes = (model_train.nbytes + model_test.nbytes) / 2**30
    data_device = device if data_bytes <= args.gpu_data_limit_gb else torch.device("cpu")
    if data_device.type == "cpu":
        print(f"[mem] {data_bytes:.2f} GB of series -> kept on CPU, streamed per batch", flush=True)
        if x_train_feat is not None:
            x_train_feat = [f.cpu() for f in x_train_feat]
            x_test_feat = [f.cpu() for f in x_test_feat]

    train_set = MVDataset(
        torch.from_numpy(model_train).float().to(data_device),
        x_train_feat,
        torch.from_numpy(train_y).long().to(data_device),
    )
    test_set = MVDataset(
        torch.from_numpy(model_test).float().to(data_device),
        x_test_feat,
        torch.from_numpy(test_y).long().to(data_device),
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    val_loader = DataLoader(train_set, batch_size=args.eval_batch_size, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.eval_batch_size, num_workers=0)

    model_list, optimizer_list = build_models(args, num_channels, num_classes, device, feat_dims)

    kb_data_path = os.path.join(
        args.source_dir,
        "source_load_all_bal_" + str(int(args.rag_target_total_size / 10000)),
        "source_data.dat",
    )

    autocast = torch.cuda.amp.autocast(enabled=bool(args.amp), dtype=torch.bfloat16)
    index_raw = None
    min_val_loss = float("inf")
    test_accuracy, test_macro_f1, val_acc = 0.0, 0.0, 0.0
    evals_without_improvement, last_epoch = 0, 0
    start_time = time.time()

    for epoch in range(max_epoch):
        last_epoch = epoch
        if (
            use_r2r
            and epoch >= args.rag_start_epoch
            and (epoch - args.rag_start_epoch) % args.rag_epoch == 0
        ):
            index_raw = build_faiss_stream(
                psg_kb,
                model_list[0],
                data_path=kb_data_path,
                device=device,
                batch_size=4096 * 2,
                index_type=args.rag_type,
                metric=args.rag_metric,
                nlist=args.rag_nlist,
                gpu_id=int(args.cuda.split(":")[-1]),
                norm_d=args.rag_datanorm,
            )
            print("FAISS index built successfully.", flush=True)

        epoch_train_loss, num_iterations = 0.0, 0
        for m_j in range(args.ensemble_num_model):
            model_list[m_j].train()
            for x, m_features, y in train_loader:
                x, y = move_to_device(x, device), move_to_device(y, device)
                feats = move_to_device(m_features, device) if use_r2r else None
                optimizer_list[m_j].zero_grad()
                with autocast:
                    _, step_loss = model_list[m_j](x, y, feats, index_raw)
                step_loss.backward()
                optimizer_list[m_j].step()
                epoch_train_loss += step_loss.item()
                num_iterations += 1
        epoch_train_loss /= max(num_iterations, 1)

        if epoch % args.eval_every == 0 or epoch == max_epoch - 1:
            val_loss, val_acc, _ = evaluate_model_mv(
                val_loader,
                model_list,
                index_raw,
                use_r2r=use_r2r,
                amp=bool(args.amp),
                device=device,
            )
            if val_loss < min_val_loss:
                min_val_loss = val_loss
                evals_without_improvement = 0
                _, test_accuracy, test_macro_f1 = evaluate_model_mv(
                    test_loader,
                    model_list,
                    index_raw,
                    use_r2r=use_r2r,
                    amp=bool(args.amp),
                    device=device,
                )
            else:
                evals_without_improvement += 1

            print(
                f"epoch {epoch} | train loss {epoch_train_loss:.4f} | train acc {val_acc:.4f} "
                f"| test acc {test_accuracy:.4f} | test macro-f1 {test_macro_f1:.4f} "
                f"| {time.time() - start_time:.0f}s",
                flush=True,
            )

            if 0 < args.early_stop_patience <= evals_without_improvement:
                print(
                    f"[early stop] no improvement for {evals_without_improvement} "
                    f"evaluations at epoch {epoch}",
                    flush=True,
                )
                break

    train_time = time.time() - start_time

    save_uea_result(
        args.save_path,
        {
            "dataset": dataset,
            "test_accuracy": f"{test_accuracy:.4f}",
            "train_time": train_time,
        },
    )
    print(f"Training end: test_accuracy = {test_accuracy:.4f}", flush=True)

    del model_list, optimizer_list, train_set, test_set, index_raw, psg_q, psg_kb
    torch.cuda.empty_cache()


def main():
    args = get_args()
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")

    args.mode = MODE
    args.new_num_channels = NEW_NUM_CHANNELS
    args.seq_len = SEQ_LEN
    args.large_epoch = LARGE_EPOCH
    args.eval_every = EVAL_EVERY
    args.early_stop_patience = EARLY_STOP_PATIENCE
    args.eval_batch_size = EVAL_BATCH_SIZE
    args.gpu_data_limit_gb = GPU_DATA_LIMIT_GB
    args.amp = AMP
    args.smooth_ratio = SMOOTH_RATIO
    args.shape_ratio = SHAPE_RATIO
    args.scale_len = SCALE_LEN
    args.rag_start_epoch = RAG_START_EPOCH
    args.rag_epoch = RAG_EPOCH
    args.load_checkpoint_path = args.finetune_checkpoint_path

    args.rag_datanorm, args.rag_tsfm_datanorm = RAG_PROCESS_MAP["normall"]

    if not os.path.isabs(args.save_path):
        args.save_path = os.path.join(PROJECT_DIR, "result", args.save_path)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    datasets = (
        UEA10_DATASETS if args.datasets == "all" else [d for d in args.datasets.split(",") if d]
    )
    print(f"Running {len(datasets)} datasets on {device}; results -> {args.save_path}", flush=True)

    for dataset in datasets:
        batch_override = None
        for attempt in range(OOM_BATCH_RETRIES + 1):
            try:
                run_dataset(args, dataset, device, batch_override)
                break
            except Exception as exc:
                import traceback

                traceback.print_exc()
                torch.cuda.empty_cache()
                retry_base = getattr(args, "active_batch_size", None)
                if (
                    is_oom_error(exc)
                    and attempt < OOM_BATCH_RETRIES
                    and isinstance(retry_base, int)
                ):
                    batch_override = max(4, (batch_override or retry_base) // 2)
                    print(f"[OOM] {dataset}: retrying with batch_size={batch_override}", flush=True)
                    time.sleep(60)
                    continue
                print(f"[ERROR] dataset {dataset} failed, moving on: {exc}", flush=True)
                break


if __name__ == "__main__":
    main()
