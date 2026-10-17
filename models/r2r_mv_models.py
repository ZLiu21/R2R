"""UniShape with a trainable linear channel adapter for multivariate classification.

LinearChannelCombiner projects d input channels to d_new mixed channels.
UniShape encodes the mixed channels independently and concatenates their embeddings.
With use_r2r=False, the model uses the adapter, backbone, and classification head.
With use_r2r=True, it also fuses query features and retrieved knowledge.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.unishapemodel_r2r import UniShapeR2R, rag_scheme_ot


class LinearChannelCombiner(nn.Module):
    """Trainable linear projection of the channel axis: (B, d, L) -> (B, d_new, L)."""

    def __init__(self, num_channels, new_num_channels):
        super().__init__()
        self.num_channels = num_channels
        self.new_num_channels = new_num_channels
        self.transformation = nn.Linear(num_channels, new_num_channels)

    def forward(self, x):
        return self.transformation(x.transpose(1, 2)).transpose(1, 2)


class UniShapeMVR2R(UniShapeR2R):
    """Linear-adapter UniShape, optionally augmented with the R2R retrieval branch."""

    def __init__(self, config, num_channels, new_num_channels=10, use_r2r=True, **kwargs):
        super().__init__(config=config, **kwargs)

        self.use_r2r = use_r2r
        self.new_num_channels = new_num_channels
        in_channels = kwargs["in_channels"]

        self.adapter = LinearChannelCombiner(num_channels, new_num_channels)
        self.channel_proj = nn.Linear(in_channels * new_num_channels, in_channels)
        nn.init.trunc_normal_(self.channel_proj.weight, std=0.02)
        nn.init.constant_(self.channel_proj.bias, 0)

    def _encode_single(self, x):
        """Univariate UniShape encoder: (B, 1, L) -> (class token, shape tokens)."""
        _i = self.scale_len - 1
        if _i == 4:
            x_embed = self.unit_scale_list[_i](x)
        else:
            x_embed = self.unit_scale_list_finetune[_i](x)

        cls_incep_token_list = self.inceptime_token(x_embed.permute(0, 2, 1)).permute(0, 2, 1)
        cls_incep_token_list = self.drop_token(self.layer_norm_inc(cls_incep_token_list))
        cls_incep_token_list = self.act_gelu_inc(cls_incep_token_list)
        _attn_x_score = self.attention_head(cls_incep_token_list)
        attn_shape_embds = cls_incep_token_list * _attn_x_score

        cls_tokens = torch.mean(attn_shape_embds, dim=1).unsqueeze(1)
        x_embed = x_embed.squeeze(1)
        return self.transformer_enc(x_embed, cls_token_in=cls_tokens)

    def encode(self, x):
        """(B, d, L) -> concatenated class tokens over the d_new adapted channels."""
        x = self.adapter(x)
        b, c, l = x.shape
        tok, shp = self._encode_single(x.reshape(b * c, 1, l))
        tokens = tok.reshape(b, c * tok.shape[-1])
        shapes = shp.reshape(b, c, shp.shape[1], shp.shape[2]).mean(dim=1)
        return tokens, shapes

    def forward(self, x, labels=None, m_features=None, index_rag=None):
        # knowledge-base embedding path used by build_faiss_stream
        if (labels is None) and (m_features is not None) and self.use_r2r:
            m_input = {
                "raw": m_features[0],
                "ds2": m_features[1],
                "ds4": m_features[2],
                "psg": m_features[3],
                "gated": m_features[4],
            }
            return self.m_projection(m_input)

        cat_tokens, shape_tokens = self.encode(x)
        trans_enc_class_token = self.channel_proj(cat_tokens)

        if self.use_r2r and m_features is not None:
            m_input = {
                "raw": m_features[0],
                "ds2": m_features[1],
                "ds4": m_features[2],
                "psg": m_features[3],
                "gated": m_features[4],
            }
            cls_m = self.m_projection(m_input)

            if index_rag is not None:
                cls_rag = self.rag_proj(
                    rag_scheme_ot(cls_m.detach().float(), index_rag, k=self.faiss_near_num).to(
                        cls_m.dtype
                    )
                )
            else:
                cls_rag = None

            trans_enc_class_token = self.tri_fusion(trans_enc_class_token, cls_m, cls_rag)

        b, c, d = shape_tokens.shape
        shape_tokens = self.fc_token_shape(shape_tokens.reshape(-1, d)).reshape(b, c, d)
        shape_attn_x_score = self.attention_head(shape_tokens).squeeze(-1)

        k = max(int(c * self.shape_ratio), 1)
        topk_scores, topk_indices = torch.topk(
            shape_attn_x_score, k=k, dim=1, largest=True, sorted=False
        )
        topk_indices_exp = topk_indices.unsqueeze(-1).expand(-1, -1, d)
        high_atten_shape_tokens = torch.gather(shape_tokens, dim=1, index=topk_indices_exp)

        cls_results = self.fc(trans_enc_class_token)

        if labels is None:
            return cls_results

        # class prototypes updated with momentum, as in UniShapeR2R
        features = self.fc_token_shape(trans_enc_class_token)
        momentum = 0.9
        n_cls, dim = self.class_proto_centers.shape
        batch_centers = torch.zeros_like(self.class_proto_centers)
        counts = torch.zeros(n_cls, device=features.device)
        for cl in labels.unique():
            mask = labels == cl
            if mask.sum() == 0:
                continue
            batch_centers[cl] = features[mask].float().mean(dim=0)
            counts[cl] = 1.0

        new_centers = momentum * self.class_proto_centers + (1 - momentum) * batch_centers
        new_centers = torch.where(counts.view(-1, 1) > 0, new_centers, self.class_proto_centers)

        if self.training:
            self.class_proto_centers.data = new_centers.data
        centers = F.normalize(self.class_proto_centers, dim=1)

        finetune_ce_loss = F.cross_entropy(cls_results, labels, label_smoothing=self.smooth_ratio)

        b, t, dim = high_atten_shape_tokens.shape
        flattened_tokens = F.normalize(high_atten_shape_tokens.view(b * t, dim), dim=1)
        expanded_labels = labels.unsqueeze(1).expand(-1, t).reshape(-1)
        token_proto_logits = torch.matmul(flattened_tokens, centers.T.to(flattened_tokens.dtype))
        per_token_loss = F.cross_entropy(
            token_proto_logits / self.tau, expanded_labels, reduction="none"
        )
        per_token_loss = per_token_loss.view(b, t)
        token_proto_loss = (
            (per_token_loss * topk_scores).sum(dim=1) / topk_scores.sum(dim=1)
        ).mean()

        if self.shape_ratio == 0.0:
            total_loss = finetune_ce_loss
        else:
            total_loss = finetune_ce_loss + self.shape_alpha * token_proto_loss

        return cls_results, total_loss
