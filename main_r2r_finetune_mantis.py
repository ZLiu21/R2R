"""Supervised R2R + Mantis fine-tuning on the 128 UCR datasets (Mantis backbone only)."""

import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datapre.preprocessing import fill_nan_value
from models.mantis_backbone import Mantis8M
from models.mantismodel_r2r import MantisR2R
from utils.tsfms_para import (
    MANTIS_BATCH_SIZE,
    MANTIS_FUSION_NORM,
    MANTIS_LABEL_SMOOTHING,
    MANTIS_QUERY_CONFIG,
    MANTIS_RAG_EPOCH,
)
from utils.util import (
    PSGQueryGPU,
    UCRDataset,
    build_dataset_raw_split,
    build_faiss_stream,
    evaluate_model,
    getInteSet,
    normalize_per_series,
    set_seed_all,
)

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
    parser.add_argument("--num_class", type=int, default=0, help="number of class")
    parser.add_argument("--input_size", type=int, default=1, help="input_size")

    parser.add_argument("--ensemble_num_model", type=int, default=5)

    parser.add_argument("--weight_decay", type=float, default=0.05, help="weight decay")
    parser.add_argument("--batch_size", type=int, default=512, help="")
    parser.add_argument("--epoch", type=int, default=500, help="training epoch")
    parser.add_argument("--cuda", type=str, default="cuda:0")

    parser.add_argument("--rag_epoch", type=int, default=150, help="")
    parser.add_argument("--smooth_ratio", type=float, default=0.0, help="")
    parser.add_argument("--psg_fusion_norm", type=str, default="LayerNorm", help="")
    parser.add_argument("--faiss_near_num", type=int, default=20, help="")

    parser.add_argument("--rag_type", type=str, default="IVFPQ", help="")
    parser.add_argument(
        "--rag_type_backbone",
        type=str,
        default="mantis",
        help="minirocket, multirocket, mantis",
    )
    parser.add_argument("--rag_metric", type=str, default="COSINE", help="IP, L2, COSINE")
    parser.add_argument("--rag_nlist", type=int, default=256, help="256, 1024")
    parser.add_argument("--rag_gpu_id", type=int, default=0, help="FAISS GPU index")
    parser.add_argument("--rag_target_total_size", type=int, default=100000, help="100000")

    parser.add_argument(
        "--save_path", type=str, default="r2r_mantis_ucr.csv", help="path to save test accuracy"
    )

    parser.add_argument(
        "--source_dir",
        default=".",
        help="Parent of source_load_all_bal_N knowledge-base directories.",
    )

    args = parser.parse_args()
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    set_seed_all(args.random_seed)
    args.rag_gpu_id = int(args.cuda.split(":")[-1])

    args.psg_fusion_norm = MANTIS_FUSION_NORM[args.dataset]
    args.smooth_ratio = MANTIS_LABEL_SMOOTHING[args.dataset]
    args.rag_epoch = MANTIS_RAG_EPOCH[args.dataset]
    args.rag_type_backbone = MANTIS_QUERY_CONFIG[args.dataset]["backbone"]

    print("args.rag_type_backbone = ", args.rag_type_backbone)

    if MANTIS_QUERY_CONFIG[args.dataset]["process"] == "normq":
        args.rag_datanorm = "norm"
        args.rag_tsfm_datanorm = "no-norm"
    elif MANTIS_QUERY_CONFIG[args.dataset]["process"] == "normall":
        args.rag_datanorm = "norm"
        args.rag_tsfm_datanorm = "norm"
    elif MANTIS_QUERY_CONFIG[args.dataset]["process"] == "nonorm":
        args.rag_datanorm = "no-norm"
        args.rag_tsfm_datanorm = "no-norm"

    if not os.path.isabs(args.save_path):
        args.save_path = os.path.join(PROJECT_DIR, "result", args.save_path)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    source_dir = args.source_dir
    train_dir_s = "source_load_all_bal_" + str(int(args.rag_target_total_size / 10000))
    full_train_dir = os.path.join(source_dir, train_dir_s)
    source_dir = full_train_dir + "/"

    train_x, train_target, test_x, test_target, num_classes = build_dataset_raw_split(args)
    args.num_class = num_classes
    if train_x.shape[0] < args.batch_size:
        args.batch_size = train_x.shape[0]

    train_x = train_x[:, :, np.newaxis]
    test_x = test_x[:, :, np.newaxis]

    _mantis_bz = MANTIS_BATCH_SIZE[args.dataset]
    if _mantis_bz == -1:

        args.batch_size = train_x.shape[0]
    else:

        args.batch_size = min(_mantis_bz, train_x.shape[0])
    print(
        "mantis batch_size: dataset = {}, table = {}, train_size = {} -> batch_size = {}".format(
            args.dataset, _mantis_bz, train_x.shape[0], args.batch_size
        )
    )

    args.num_class = num_classes
    args.seq_len = train_x.shape[1]
    args.input_size = train_x.shape[2]
    args.out_channels = num_classes

    train_dataset, val_dataset, test_dataset = fill_nan_value(train_x, train_x, test_x)
    val_target = train_target

    query512_train_dataset = getInteSet(train_x.transpose(0, 2, 1))
    query512_train_dataset = np.squeeze(query512_train_dataset, axis=2).transpose(0, 2, 1)
    query512_test_dataset = getInteSet(test_x.transpose(0, 2, 1))
    query512_test_dataset = np.squeeze(query512_test_dataset, axis=2).transpose(0, 2, 1)

    psg_train_dataset = normalize_per_series(
        query512_train_dataset.transpose(0, 2, 1), norm=args.rag_datanorm
    )
    psg_test_dataset = normalize_per_series(
        query512_test_dataset.transpose(0, 2, 1), norm=args.rag_datanorm
    )

    if args.rag_type_backbone == "mantis":

        print("Loading Mantis8M zero-shot model for RAG backbone...")
        zero_shot_model_list = []
        scales = [1, 2, 4]

        for s_len in scales:
            zero_shot_model = Mantis8M(device=device)
            zero_shot_model = zero_shot_model.from_pretrained("paris-noah/Mantis-8M")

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

    lr_list = [1e-3, 5e-4, 2e-3, 5e-3, 1e-2]
    for _i in range(args.ensemble_num_model):
        seed_i = args.random_seed + _i
        set_seed_all(seed_i)

        model = MantisR2R(
            config=args,
            out_channels=args.out_channels,
            device=device,
            psg_fusion_norm=args.psg_fusion_norm,
            in_features_raw_m=X_train_transformed[0].shape[1],
            in_features_ds2_m=X_train_transformed[1].shape[1],
            in_features_ds4_m=X_train_transformed[2].shape[1],
            in_features_psg_m=X_train_transformed[3].shape[1],
            in_features_gated_m=X_train_transformed[4].shape[1],
            rag_feature_dim=(128 * 2),
            smooth_ratio=args.smooth_ratio,
        )

        model = model.to(device)
        optimizer = torch.optim.AdamW(
            [{"params": model.parameters()}], lr=lr_list[_i], weight_decay=args.weight_decay
        )
        model_list.append(model)
        optimizer_list.append(optimizer)

    print("Start finetuning: ")

    train_dataset = getInteSet(train_dataset.transpose(0, 2, 1))
    train_dataset = np.squeeze(train_dataset, axis=2).transpose(0, 2, 1)

    val_dataset = getInteSet(val_dataset.transpose(0, 2, 1))
    val_dataset = np.squeeze(val_dataset, axis=2).transpose(0, 2, 1)

    test_dataset = getInteSet(test_dataset.transpose(0, 2, 1))
    test_dataset = np.squeeze(test_dataset, axis=2).transpose(0, 2, 1)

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

    # Rebuild the index every rag_epoch epochs in (200, 410); (200, 370) when rag_epoch is 50.
    start_epoch = 200
    if args.rag_epoch == 50:
        end_epoch = 370
    else:
        end_epoch = 410

    psg_index_m = psg_m

    for epoch in range(args.epoch):
        epoch_train_loss = 0
        num_iterations = 0

        if (epoch > start_epoch) and ((epoch + 1) % args.rag_epoch == 0) and (epoch < end_epoch):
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

            epoch_train_loss /= num_steps

        val_loss, val_accu = evaluate_model(args, val_loader, model_list, index_raw)

        if min_val_loss > val_loss:
            min_val_loss = val_loss
            end_val_epoch = epoch
            test_loss, test_accuracy = evaluate_model(args, test_loader, model_list, index_raw)

        if epoch % 50 == 0:
            print(
                "epoch : {}, train loss: {} , test_accuracy : {}".format(
                    epoch, epoch_train_loss, test_accuracy
                )
            )

    train_time = time.time() - start_time

    save_results_to_csv(args, test_accuracy, train_time)

    print("Training end: test_accuracy = ", test_accuracy)
    print("Finish finetuning!")


if __name__ == "__main__":
    main()
