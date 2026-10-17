"""Frozen R2R + UniShape features and random-forest classification on 30 extra datasets."""

import argparse
import os
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from models.unishapemodel_zeroshot_r2r import UniShapeR2R
from utils.util import (
    PSGQueryGPU,
    UCRDataset,
    build_30new_dataset_raw_split,
    build_faiss_stream,
    getInteSet,
    load_pretrained_model,
    set_seed,
    zero_feature_extraction,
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

    parser.add_argument("--dataset", type=str, default="Colposcopy", help="Dataset name")
    parser.add_argument(
        "--dataroot", type=str, default="./30NewDatasets", help="Dataset archive root"
    )
    parser.add_argument("--num_class", type=int, default=0, help="number of class")

    parser.add_argument("--in_channels", type=int, default=128)
    parser.add_argument("--window_emb_dim", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--scale_len", type=int, default=4)

    parser.add_argument("--batch_size", type=int, default=512, help="")

    parser.add_argument("--cuda", type=str, default="cuda:0")

    parser.add_argument("--smooth_ratio", type=float, default=0.0, help="")
    parser.add_argument("--psg_fusion_norm", type=str, default="LayerNorm", help="")
    parser.add_argument("--faiss_near_num", type=int, default=20, help="")

    parser.add_argument("--rag_type", type=str, default="IVFPQ", help="")
    parser.add_argument("--rag_type_backbone", type=str, default="multirocket", help="")
    parser.add_argument("--rag_metric", type=str, default="COSINE", help="IP, L2, COSINE")
    parser.add_argument("--rag_nlist", type=int, default=256, help="256, 1024")
    parser.add_argument("--rag_gpu_id", type=int, default=0, help="FAISS GPU index")
    parser.add_argument("--rag_target_total_size", type=int, default=100000, help="100000")

    parser.add_argument(
        "--save_path", type=str, default="r2r_zeroshot_30new.csv", help="path to save test accuracy"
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

    args = parser.parse_args()

    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    args.rag_gpu_id = int(args.cuda.split(":")[-1])
    set_seed(args)

    if not os.path.isabs(args.save_path):
        args.save_path = os.path.join(PROJECT_DIR, "result", args.save_path)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    train_x, train_target, test_x, test_target, num_classes = build_30new_dataset_raw_split(args)
    train_x = train_x.transpose(0, 2, 1)
    test_x = test_x.transpose(0, 2, 1)

    args.num_class = num_classes
    args.seq_len = train_x.shape[1]
    args.model_series_size = train_x.shape[1]
    args.input_size = train_x.shape[2]
    args.model_series_size = 512
    args.seq_len = 512
    args.out_channels = num_classes
    args.load_checkpoint_path = args.zeroshot_checkpoint_path

    train_dataset = getInteSet(train_x.transpose(0, 2, 1))
    train_dataset = np.squeeze(train_dataset, axis=2).transpose(0, 2, 1)
    test_dataset = getInteSet(test_x.transpose(0, 2, 1))
    test_dataset = np.squeeze(test_dataset, axis=2).transpose(0, 2, 1)

    le = LabelEncoder()
    train_target = le.fit_transform(train_target)
    test_target = le.transform(test_target)

    source_dir = args.source_dir
    train_dir_s = "source_load_all_bal_" + str(int(args.rag_target_total_size / 10000))
    full_train_dir = os.path.join(source_dir, train_dir_s)
    source_dir = full_train_dir + "/"

    psg_m = PSGQueryGPU(
        random_state=args.random_seed, device=device, type_backbone=args.rag_type_backbone
    )
    X_train_transformed = psg_m.fit_transform(train_dataset.transpose(0, 2, 1))
    X_test_transformed = psg_m.transform(test_dataset.transpose(0, 2, 1))

    model_list = []
    for _ in range(1):
        model = UniShapeR2R(
            config=args,
            series_size=args.model_series_size,
            in_channels=args.in_channels,
            window_emb_dim=args.window_emb_dim,
            out_channels=args.out_channels,
            window_size=args.window_size,
            stride=args.stride,
            shape_alpha=0.01,
            shape_sparse_ratio=0.6,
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
        model_list.append(model)

    print("Start zero shot feature extraction and evaluate: ")

    start_time = time.time()

    train_set = UCRDataset(
        torch.from_numpy(train_dataset).type(torch.FloatTensor).to(device),
        X_train_transformed,
        torch.from_numpy(train_target).type(torch.FloatTensor).to(device).to(torch.int64),
    )
    test_set = UCRDataset(
        torch.from_numpy(test_dataset).type(torch.FloatTensor).to(device),
        X_test_transformed,
        torch.from_numpy(test_target).type(torch.FloatTensor).to(device).to(torch.int64),
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=0, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, num_workers=0)

    index_raw = build_faiss_stream(
        psg_m,
        model_list[0],
        data_path=source_dir + "source_data.dat",
        device=device,
        batch_size=4096 * 2,
        index_type=args.rag_type,
        metric=args.rag_metric,
        nlist=args.rag_nlist,
        gpu_id=args.rag_gpu_id,
    )
    train_embeds, train_labels = zero_feature_extraction(train_loader, model_list, index_raw)
    test_embeds, test_labels = zero_feature_extraction(test_loader, model_list, index_raw)

    # The backbone is frozen; the downstream classifier uses labeled training features.
    predictor = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
    predictor.fit(train_embeds, train_labels)

    y_pred = predictor.predict(test_embeds)
    test_accuracy = accuracy_score(test_labels, y_pred)

    train_time = time.time() - start_time

    save_results_to_csv(args, test_accuracy, train_time)

    print("test_accuracy = ", test_accuracy)
    print("Done!")


if __name__ == "__main__":
    main()
