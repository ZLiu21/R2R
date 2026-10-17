"""Supervised R2R + UniShape fine-tuning on the 128 UCR datasets (UniShape backbone only)."""

import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from datapre.preprocessing import fill_nan_value
from models.unishapemodel_r2r import UniShapeR2R
from models.unishapemodel_zeroshot import UniShapeModel as UniShapeZeroShot
from utils.tsfms_para import (
    UNISHAPE_BATCH_SCALE,
    UNISHAPE_FUSION_NORM,
    UNISHAPE_LABEL_SMOOTHING,
    UNISHAPE_QUERY_CONFIG,
    UNISHAPE_RAG_EPOCH,
    UNISHAPE_SHAPE_RATIO,
)
from utils.util import (
    PSGQueryGPU,
    UCRDataset,
    build_dataset_raw_split,
    build_faiss_stream,
    evaluate_model,
    load_pretrained_model,
    normalize_per_series,
    set_seed_all,
)
from utils.util_fast import getInteSet_fast, restore_state, snapshot_state

PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))


def save_results_to_csv(args, accuracy, time):
    import csv
    import os

    file_exists = os.path.isfile(args.save_path)

    current_id = 1
    if file_exists:
        with open(args.save_path, "r", encoding="utf-8") as f:

            row_count = sum(1 for row in f)
            if row_count > 0:
                current_id = row_count

    row = {
        "id": current_id,
        "dataset": args.dataset,
        "test_accuracy": f"{accuracy:.4f}",
        "train_time": time,
    }

    with open(args.save_path, mode="a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"Results saved to {args.save_path} (ID: {current_id})")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--random_seed", type=int, default=42, help="shuffle seed")

    parser.add_argument("--dataset", type=str, default="CBF", help="Dataset name")

    parser.add_argument(
        "--dataroot", type=str, default="./UCRArchive_2018", help="Dataset archive root"
    )

    parser.add_argument("--in_channels", type=int, default=128)
    parser.add_argument("--window_emb_dim", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--ensemble_num_model", type=int, default=5)

    parser.add_argument("--weight_decay", type=float, default=0.05, help="weight decay")
    parser.add_argument("--epoch", type=int, default=300, help="training epoch")
    parser.add_argument("--cuda", type=str, default="cuda:0")

    parser.add_argument("--faiss_near_num", type=int, default=20, help="")

    parser.add_argument("--rag_type", type=str, default="IVFPQ", help="")
    parser.add_argument("--rag_metric", type=str, default="COSINE", help="IP, L2, COSINE")
    parser.add_argument("--rag_nlist", type=int, default=256, help="256, 1024")
    parser.add_argument("--rag_target_total_size", type=int, default=100000, help="100000")

    parser.add_argument(
        "--save_path", type=str, default="r2r_unishape_ucr.csv", help="path to save test accuracy"
    )

    parser.add_argument(
        "--source_dir",
        default=".",
        help="Parent of source_load_all_bal_N knowledge-base directories.",
    )
    parser.add_argument(
        "--zeroshot_checkpoint_path",
        default="./pretrained_model_ckpt/unishape_checkpoint_zeroshot.pth",
    )
    parser.add_argument(
        "--finetune_checkpoint_path",
        default="./pretrained_model_ckpt/unishape_checkpoint_finetune.pth",
    )

    args = parser.parse_args()
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    set_seed_all(args.random_seed)
    args.rag_gpu_id = int(args.cuda.split(":")[-1])

    # Dataset-specific settings come from the UniShape tables in utils/tsfms_para.py.
    args.psg_fusion_norm = UNISHAPE_FUSION_NORM[args.dataset]
    args.smooth_ratio = UNISHAPE_LABEL_SMOOTHING[args.dataset]
    args.rag_epoch = UNISHAPE_RAG_EPOCH[args.dataset]
    args.rag_type_backbone = UNISHAPE_QUERY_CONFIG[args.dataset]["backbone"]

    args.shape_ratio = UNISHAPE_SHAPE_RATIO[args.dataset]

    _length = UNISHAPE_QUERY_CONFIG[args.dataset]["length"]
    _process = UNISHAPE_QUERY_CONFIG[args.dataset]["process"]

    if _length == "rawlen":
        args.rag_length = "raw"
    else:
        args.rag_length = "512"

    print("args.rag_length = ", args.rag_length)
    print("args.rag_type_backbone = ", args.rag_type_backbone)

    if _process == "normq":
        args.rag_datanorm = "norm"
        args.rag_tsfm_datanorm = "no-norm"
    elif _process == "normall":
        args.rag_datanorm = "norm"
        args.rag_tsfm_datanorm = "norm"
    elif _process == "nonorm":
        args.rag_datanorm = "no-norm"
        args.rag_tsfm_datanorm = "no-norm"
    else:
        raise ValueError("unknown rag process: {}".format(_process))

    print(
        "args.rag_process = {} (rag_datanorm={}, rag_tsfm_datanorm={})".format(
            _process, args.rag_datanorm, args.rag_tsfm_datanorm
        )
    )

    if not os.path.isabs(args.save_path):
        args.save_path = os.path.join(PROJECT_DIR, "result", args.save_path)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    source_dir = args.source_dir
    train_dir_s = "source_load_all_bal_" + str(int(args.rag_target_total_size / 10000))
    full_train_dir = os.path.join(source_dir, train_dir_s)
    source_dir = full_train_dir + "/"

    train_x, train_target, test_x, test_target, num_classes = build_dataset_raw_split(args)

    train_x = train_x[:, :, np.newaxis]
    test_x = test_x[:, :, np.newaxis]

    args.batch_size = UNISHAPE_BATCH_SCALE[args.dataset]["batch_size"]
    args.scale_len = UNISHAPE_BATCH_SCALE[args.dataset]["scale_len"]

    args.model_series_size = train_x.shape[1]
    args.out_channels = num_classes

    # Preserve the original protocol: validation reuses the training set.
    train_dataset, val_dataset, test_dataset = fill_nan_value(train_x, train_x, test_x)
    val_target = train_target

    # Keep getInteSet_fast: its F-ordered output reaches the Rocket fit in PSGQueryGPU and, with
    # more than 1024 training series, changes the cuDNN kernel choice; reported results rely on it.
    query512_train_dataset = getInteSet_fast(train_x.transpose(0, 2, 1), resize=args.rag_length)
    print("query512_train_dataset.shape = ", query512_train_dataset.shape)
    if args.rag_length == "512":
        query512_train_dataset = np.squeeze(query512_train_dataset, axis=2).transpose(0, 2, 1)
    else:
        query512_train_dataset = query512_train_dataset.transpose(0, 2, 1)
    query512_test_dataset = getInteSet_fast(test_x.transpose(0, 2, 1), resize=args.rag_length)
    if args.rag_length == "512":
        query512_test_dataset = np.squeeze(query512_test_dataset, axis=2).transpose(0, 2, 1)
    else:
        query512_test_dataset = query512_test_dataset.transpose(0, 2, 1)

    psg_train_dataset = normalize_per_series(
        query512_train_dataset.transpose(0, 2, 1), norm=args.rag_datanorm
    )
    psg_test_dataset = normalize_per_series(
        query512_test_dataset.transpose(0, 2, 1), norm=args.rag_datanorm
    )

    if args.rag_type_backbone == "unishape":
        config = SimpleNamespace()
        config.in_channels = 128
        config.num_class = num_classes

        if args.rag_length == "512":
            config.seq_len = 512
            config.model_series_size = 512
        else:
            config.seq_len = train_x.shape[1]
            config.model_series_size = train_x.shape[1]

        config.input_size = 1
        config.out_channels = num_classes
        config.window_emb_dim = 128
        config.window_size = 16
        config.stride = 16
        config.scale_len = 4
        config.load_checkpoint_path = args.zeroshot_checkpoint_path
        zero_shot_model_list = []
        scales = [1, 2, 4]

        for s_len in scales:
            zero_shot_model = UniShapeZeroShot(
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
            zero_shot_model = load_pretrained_model(config, zero_shot_model)
            zero_shot_model = zero_shot_model.to(device)
            zero_shot_model.eval()
            zero_shot_model_list.append(zero_shot_model)

        psg_m = PSGQueryGPU(
            random_state=args.random_seed,
            device=device,
            type_backbone=args.rag_type_backbone,
            zero_shot_models=zero_shot_model_list,
        )
    else:
        psg_m = PSGQueryGPU(
            random_state=args.random_seed, device=device, type_backbone=args.rag_type_backbone
        )

    X_train_transformed = psg_m.fit_transform(psg_train_dataset)
    X_test_transformed = psg_m.transform(psg_test_dataset)

    model_list = []
    optimizer_list = []
    # Each ensemble member retains its original learning rate and seed offset.
    lr_list = [1e-3, 5e-4, 2e-3, 5e-3, 1e-2]
    for _i in range(args.ensemble_num_model):
        seed_i = args.random_seed + _i
        set_seed_all(seed_i)

        args.load_checkpoint_path = args.finetune_checkpoint_path
        model = UniShapeR2R(
            config=args,
            series_size=args.model_series_size,
            in_channels=args.in_channels,
            window_emb_dim=args.window_emb_dim,
            out_channels=args.out_channels,
            window_size=args.window_size,
            stride=args.stride,
            pre_training=False,
            shape_alpha=0.05,
            shape_ratio=args.shape_ratio,
            scale_len=args.scale_len,
            psg_fusion_norm=args.psg_fusion_norm,
            in_features_raw_m=X_train_transformed[0].shape[1],
            in_features_ds2_m=X_train_transformed[1].shape[1],
            in_features_ds4_m=X_train_transformed[2].shape[1],
            in_features_psg_m=X_train_transformed[3].shape[1],
            in_features_gated_m=X_train_transformed[4].shape[1],
            rag_feature_dim=(128 * 2),
            smooth_ratio=args.smooth_ratio,
        )
        model = load_pretrained_model(args, model)

        model = model.to(device)
        optimizer = torch.optim.AdamW(
            [{"params": model.parameters()}], lr=lr_list[_i], weight_decay=args.weight_decay
        )
        model_list.append(model)
        optimizer_list.append(optimizer)

    print("Start finetuning: ")

    if args.rag_type_backbone == "unishape":
        config = SimpleNamespace()
        config.in_channels = 128
        config.num_class = num_classes
        config.seq_len = 512
        config.model_series_size = 512
        config.input_size = 1
        config.out_channels = num_classes
        config.window_emb_dim = 128
        config.window_size = 16
        config.stride = 16
        config.scale_len = 4
        config.load_checkpoint_path = args.zeroshot_checkpoint_path
        zero_shot_model_list = []
        scales = [1, 2, 4]

        for s_len in scales:
            zero_shot_model = UniShapeZeroShot(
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
            zero_shot_model = load_pretrained_model(config, zero_shot_model)
            zero_shot_model = zero_shot_model.to(device)
            zero_shot_model.eval()
            zero_shot_model_list.append(zero_shot_model)

        psg_m_raw = PSGQueryGPU(
            random_state=args.random_seed,
            device=device,
            type_backbone=args.rag_type_backbone,
            zero_shot_models=zero_shot_model_list,
        )
    else:
        psg_m_raw = PSGQueryGPU(
            random_state=args.random_seed, device=device, type_backbone=args.rag_type_backbone
        )

    psg_m_raw.fit_transform(np.random.randn(100, 1, 512))

    if args.rag_tsfm_datanorm == "norm":
        print("train_dataset.shape = ", train_dataset.shape)
        train_dataset = normalize_per_series(
            train_dataset.transpose(0, 2, 1), norm=args.rag_tsfm_datanorm
        ).transpose(0, 2, 1)
        print("train_dataset after norm shape = ", train_dataset.shape)
        val_dataset = normalize_per_series(
            val_dataset.transpose(0, 2, 1), norm=args.rag_tsfm_datanorm
        ).transpose(0, 2, 1)
        test_dataset = normalize_per_series(
            test_dataset.transpose(0, 2, 1), norm=args.rag_tsfm_datanorm
        ).transpose(0, 2, 1)

    train_set = UCRDataset(
        torch.from_numpy(train_dataset).type(torch.FloatTensor).to(device),
        X_train_transformed,
        torch.from_numpy(train_target).type(torch.FloatTensor).to(device).to(torch.int64),
    )
    val_set = UCRDataset(
        torch.from_numpy(val_dataset).type(torch.FloatTensor).to(device),
        X_train_transformed,
        torch.from_numpy(val_target).type(torch.FloatTensor).to(device).to(torch.int64),
    )
    test_set = UCRDataset(
        torch.from_numpy(test_dataset).type(torch.FloatTensor).to(device),
        X_test_transformed,
        torch.from_numpy(test_target).type(torch.FloatTensor).to(device).to(torch.int64),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, num_workers=0)

    num_steps = train_set.__len__() // args.batch_size + 1
    min_val_loss = float("inf")
    test_accuracy = 0

    start_time = time.time()
    index_raw = None

    start_epoch = 0
    end_epoch = 210
    if args.rag_epoch == 50:
        end_epoch = 170

    psg_index_m = psg_m

    best_states = None
    best_index_raw = None
    best_epoch = -1

    for epoch in range(args.epoch):
        epoch_train_loss = 0
        num_iterations = 0

        if (epoch > start_epoch) and ((epoch + 1) % args.rag_epoch == 0) and (epoch < end_epoch):
            if args.rag_length == "raw":
                psg_index_m = psg_m_raw
            # Rebuild with the last ensemble member, as in the original loop.
            index_raw = build_faiss_stream(
                psg_index_m,
                model_list[-1],
                data_path=source_dir + "source_data.dat",
                device=device,
                batch_size=4096 * 2,
                index_type=args.rag_type,
                metric=args.rag_metric,
                nlist=args.rag_nlist,
                gpu_id=args.rag_gpu_id,
                norm_d=args.rag_datanorm,
            )
            print("FAISS index built successfully.")

        for m_j in range(args.ensemble_num_model):

            for x, _rockt, y in train_loader:
                optimizer_list[m_j].zero_grad()

                model_list[m_j].train()
                pred, step_loss = model_list[m_j](x, y, _rockt, index_raw)
                step_loss.backward()
                optimizer_list[m_j].step()
                epoch_train_loss += step_loss.item()
                num_iterations += 1

            # Reciprocal multiplication matches the CUDA scalar division behind the reported logs.
            epoch_train_loss *= 1.0 / num_steps

        val_loss, val_accu = evaluate_model(args, val_loader, model_list, index_raw)

        # Keep the best-validation checkpoint and its index; evaluate the test set once at the end.
        if min_val_loss > val_loss:
            min_val_loss = val_loss
            best_states = snapshot_state(model_list, best_states, device="cpu")
            best_index_raw = index_raw
            best_epoch = epoch

        if epoch % 50 == 0:
            print(
                "epoch : {}, train loss: {} , test_accuracy : {}".format(
                    epoch, epoch_train_loss, test_accuracy
                )
            )

    if best_states is not None:
        restore_state(model_list, best_states)
        test_loss, test_accuracy = evaluate_model(args, test_loader, model_list, best_index_raw)
        print("Deferred test evaluation at best val epoch = {}".format(best_epoch))

    train_time = time.time() - start_time

    save_results_to_csv(args, test_accuracy, train_time)

    print("Training end: test_accuracy = ", test_accuracy)
    print("Finish finetuning!")


if __name__ == "__main__":
    main()
