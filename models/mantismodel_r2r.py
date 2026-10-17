import argparse
import datetime
import os

import numpy as np
import torch
import math
import torch.nn as nn
from torch.distributions.normal import Normal
from timm.models.layers import trunc_normal_
import torch.nn.functional as F
import faiss
from models.mantis_backbone import Mantis8M


class TriFusionResidual(nn.Module):
    def __init__(self, dim=128):
        super().__init__()

        self.gate_m = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

        self.gate_r = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

        self.norm = nn.LayerNorm(dim)

    def forward(self, z_u, z_m, z_r=None):
        g_m = self.gate_m(z_u)

        if z_r is None:
            z = z_u + g_m * z_m
        else:
            g_r = self.gate_r(z_u)
            z = z_u + g_m * z_m + g_r * z_r

        return self.norm(z)


class MFeatureFusion(nn.Module):
    def __init__(
        self,
        in_features_dict: dict,
        proj_out_dims: dict = None,
        final_dim: int = 128,
        dropout: float = 0.1,
        psg_norm: str = "BatchNorm1d",
    ):
        super().__init__()

        if proj_out_dims is None:
            proj_out_dims = {"raw": 64, "ds2": 32, "ds4": 32, "psg": 8, "gated": 16}

        def make_projection(in_dim, out_dim):
            if psg_norm == "BatchNorm1d":
                return nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.BatchNorm1d(out_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            else:
                return nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.LayerNorm(out_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )

        self.projections = nn.ModuleDict(
            {
                feat: make_projection(in_features_dict[feat], proj_out_dims[feat])
                for feat in in_features_dict
            }
        )

        self.feature_gates = nn.ParameterDict(
            {feat: nn.Parameter(torch.ones(proj_out_dims[feat])) for feat in in_features_dict}
        )

        total_dim = sum(proj_out_dims.values())
        self.final_proj = nn.Linear(total_dim, final_dim)

    def forward(self, x_dict):
        projected_feats = []
        for feat_name, x in x_dict.items():
            x_proj = self.projections[feat_name](x)
            x_proj = x_proj * self.feature_gates[feat_name]
            projected_feats.append(x_proj)

        x_cat = torch.cat(projected_feats, dim=1)
        x_out = self.final_proj(x_cat)
        return x_out


def rag_scheme_ot(query, rag_index, k=10, eps=0.1):
    device = query.device
    B, D_dim = query.shape

    query_np = query.detach().cpu().numpy().astype("float32")
    if rag_index.metric_type == "COSINE":
        faiss.normalize_L2(query_np)

    distances, indices = rag_index.index.search(query_np, k)
    neighbor_embs = rag_index.embeddings[indices]  # (B, K, Dim)
    neighbor_embs = torch.from_numpy(neighbor_embs).to(device)
    dist_t = torch.from_numpy(distances).to(device)

    if rag_index.metric_type in ["IP", "COSINE"]:
        C = torch.clamp(1.0 - dist_t, min=0.0)
    else:
        C = dist_t

    C_norm = C / (eps + 1e-8)
    C_norm = C_norm - C_norm.min(dim=1, keepdim=True)[0]

    K_mat = torch.exp(-C_norm)
    ot_coupling = K_mat / (K_mat.sum(dim=1, keepdim=True) + 1e-8)

    if torch.isnan(ot_coupling).any():
        ot_coupling = torch.ones_like(ot_coupling) / k

    ot_centroids = torch.bmm(ot_coupling.unsqueeze(1), neighbor_embs).squeeze(1)

    res = torch.cat([ot_centroids, query - ot_centroids], dim=1)
    return torch.nan_to_num(res, nan=0.0)


class MantisR2R(nn.Module):
    def __init__(
        self,
        config,
        out_channels: int,
        device,
        psg_fusion_norm="BatchNorm1d",
        in_features_raw_m=6000,
        in_features_ds2_m=3000,
        in_features_ds4_m=3000,
        in_features_psg_m=4,
        in_features_gated_m=500,
        rag_feature_dim=200,
        smooth_ratio=0.1,
    ):
        super(MantisR2R, self).__init__()

        self.smooth_ratio = smooth_ratio
        self.faiss_near_num = config.faiss_near_num
        self.device = device

        self.mantis_backbone = Mantis8M(device=device)
        self.mantis_backbone = self.mantis_backbone.from_pretrained("paris-noah/Mantis-8M")
        self.mantis_backbone = self.mantis_backbone.to(device)

        self.mantis_proj = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU())

        in_features_list = {
            "raw": in_features_raw_m,
            "ds2": in_features_ds2_m,
            "ds4": in_features_ds4_m,
            "psg": in_features_psg_m,
            "gated": in_features_gated_m,
        }
        self.m_projection = MFeatureFusion(
            in_features_dict=in_features_list, final_dim=128, psg_norm=psg_fusion_norm
        )

        self.rag_proj = nn.Sequential(
            nn.Linear(rag_feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.1),
        )

        self.tri_fusion = TriFusionResidual()
        self.fc = nn.Sequential(nn.LayerNorm(128 * 1), nn.Linear(128, out_channels))

    def forward(self, x, labels=None, m_features=None, index_rag=None):
        if (labels is None) and (m_features is not None):
            m_input = {
                "raw": m_features[0],
                "ds2": m_features[1],
                "ds4": m_features[2],
                "psg": m_features[3],
                "gated": m_features[4],
            }
            return self.m_projection(m_input)

        f_mantis_raw = self.mantis_backbone(x)
        if isinstance(f_mantis_raw, tuple):
            f_mantis_raw = f_mantis_raw[0]
        f_mantis = self.mantis_proj(f_mantis_raw)  # [B, 128]

        if m_features is not None:
            m_input = {
                "raw": m_features[0],
                "ds2": m_features[1],
                "ds4": m_features[2],
                "psg": m_features[3],
                "gated": m_features[4],
            }
            f_rocket = self.m_projection(m_input)  # [B, 128]
        else:
            f_rocket = torch.zeros(x.size(0), 128, device=x.device)

        if index_rag is not None and m_features is not None:
            rag_logits = rag_scheme_ot(f_rocket.detach(), index_rag, k=self.faiss_near_num)
            f_rag = self.rag_proj(rag_logits)
        else:
            f_rag = None

        f_fused = self.tri_fusion(f_mantis, f_rocket, f_rag)

        cls_results = self.fc(f_fused)

        if labels is not None:
            total_loss = F.cross_entropy(cls_results, labels, label_smoothing=self.smooth_ratio)
            return cls_results, total_loss

        return cls_results
