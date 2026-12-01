"""SCPGSurv model for WSI and clinical survival prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from data.clinical_schema import CATEGORY_NUM_CLASSES


class ClinicalEncoder(nn.Module):
    def __init__(
        self,
        sex_num_classes=CATEGORY_NUM_CLASSES["sex"],
        pathology_num_classes=CATEGORY_NUM_CLASSES["pathology"],
        tnm_num_classes=CATEGORY_NUM_CLASSES["tnm"],
        emb_dim=32,
        cont_hidden=32,
        out_dim=128,
    ):
        super().__init__()
        self.sex_emb = nn.Embedding(sex_num_classes, emb_dim, padding_idx=0)
        self.path_emb = nn.Embedding(pathology_num_classes, emb_dim, padding_idx=0)
        self.tnm_emb = nn.Embedding(tnm_num_classes, emb_dim, padding_idx=0)
        self.cont_bn = nn.LayerNorm(cont_hidden)
        self.cont_fc = nn.Sequential(
            nn.Linear(2, cont_hidden),
            nn.ReLU(),
            nn.Linear(cont_hidden, cont_hidden),
            nn.ReLU(),
        )
        combined_dim = emb_dim * 3 + cont_hidden
        self.head = nn.Sequential(
            nn.Linear(combined_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, sex_idx, pathology_idx, tnm_idx, cont_vals):
        s = self.sex_emb(sex_idx)
        p = self.path_emb(pathology_idx)
        t = self.tnm_emb(tnm_idx)

        cont_feat = self.cont_fc(cont_vals)
        cont_feat = self.cont_bn(cont_feat)

        combined = torch.cat([s, p, t, cont_feat], dim=1)

        out = self.head(combined)
        return out


class LearnableTokenCompressor(nn.Module):
    def __init__(
        self,
        input_dim,
        compression_dim,
        hidden_dim=768,
        merge_ratio=2,
        target_tokens=512,
        use_mlp=True,
        use_coord=True,
        coord_norm="minmax",
    ):
        super().__init__()
        self.merge_ratio = merge_ratio
        self.target_tokens = target_tokens
        self.use_mlp = use_mlp
        self.use_coord = use_coord
        self.coord_norm = coord_norm
        self.feat_proj = nn.Linear(input_dim, compression_dim)
        if self.use_coord:
            self.coord_proj = nn.Linear(2, compression_dim)
        self.W = nn.Parameter(torch.ones(merge_ratio) / merge_ratio)
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.Linear(compression_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, compression_dim),
            )

    def normalize_coords(self, coords):
        if self.coord_norm == "minmax":
            min_xy = coords.min(dim=1, keepdim=True)[0]
            max_xy = coords.max(dim=1, keepdim=True)[0]
            coords = (coords - min_xy) / (max_xy - min_xy + 1e-6)
        return coords

    def merge_once(self, X):
        r = self.merge_ratio
        B, N, D = X.shape
        if N % r != 0:
            pad_len = r - (N % r)
            pad = X[:, -1:, :].expand(B, pad_len, D)
            X = torch.cat([X, pad], dim=1)
            N = X.size(1)
        X_grouped = X.view(B, N // r, r, D)
        W = F.softmax(self.W, dim=0).view(1, 1, r, 1)
        X_merged = (X_grouped * W).sum(dim=2)
        if self.use_mlp:
            X_merged = X_merged + self.mlp(X_merged)
        return X_merged

    def forward(self, X):
        coords = X[..., :2]
        feats = X[..., 2:]

        feats = self.feat_proj(feats)

        if self.use_coord:
            coords = coords.float()
            coords = torch.sign(coords) * torch.log1p(coords.abs())
            coords = self.normalize_coords(coords)
            coord_emb = self.coord_proj(coords)
            feats = feats + coord_emb

        X = feats
        while X.size(1) > self.target_tokens:
            X = self.merge_once(X)

        return X


class SparseExpertSPCA(nn.Module):
    def __init__(self, dim, hidden_dim=384, num_experts=4, top_k=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.input_proj = nn.Linear(dim, hidden_dim)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_experts)
            ]
        )
        self.gate = nn.Linear(hidden_dim, num_experts)

    def forward(self, X):
        H = self.input_proj(X)

        B, N, D = H.shape
        H_flat = H.view(-1, D)

        gate_logits = self.gate(H_flat)

        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)

        gate_weights = F.softmax(top_k_logits, dim=-1)

        output = torch.zeros_like(H_flat)
        for i, expert in enumerate(self.experts):
            expert_mask = (top_k_indices == i).any(dim=-1)
            if not expert_mask.any():
                continue
            input_to_expert = H_flat[expert_mask]
            expert_output = expert(input_to_expert)
            weights_for_expert = gate_weights[expert_mask][
                top_k_indices[expert_mask] == i
            ]
            weighted_output = expert_output * weights_for_expert.unsqueeze(-1)
            output[expert_mask] += weighted_output

        output = output.view(B, N, D) + H
        return output


class SCPGSurv(nn.Module):
    def __init__(
        self,
        input_dim=1024,
        compression_dim=768,
        expert_spca_hidden=384,
        num_classes=4,
        clinical_out_dim=128,
        target_tokens=512,
        sex_num_classes=CATEGORY_NUM_CLASSES["sex"],
        pathology_num_classes=CATEGORY_NUM_CLASSES["pathology"],
        tnm_num_classes=CATEGORY_NUM_CLASSES["tnm"],
        spatial_merge_ratio=2,
    ):
        super().__init__()
        if spatial_merge_ratio < 2 or target_tokens < 1:
            raise ValueError(
                "merge ratio must be >= 2 and target_tokens must be positive."
            )
        self.model_config = {
            "input_dim": input_dim,
            "compression_dim": compression_dim,
            "expert_spca_hidden": expert_spca_hidden,
            "num_classes": num_classes,
            "clinical_out_dim": clinical_out_dim,
            "target_tokens": target_tokens,
            "spatial_merge_ratio": spatial_merge_ratio,
        }
        self.clinical_encoder = ClinicalEncoder(
            sex_num_classes=sex_num_classes,
            pathology_num_classes=pathology_num_classes,
            tnm_num_classes=tnm_num_classes,
            emb_dim=32,
            cont_hidden=32,
            out_dim=clinical_out_dim,
        )
        self.compressor = LearnableTokenCompressor(
            input_dim=input_dim,
            compression_dim=compression_dim,
            hidden_dim=compression_dim,
            target_tokens=target_tokens,
            merge_ratio=spatial_merge_ratio,
        )
        self.expert_spca = SparseExpertSPCA(
            dim=compression_dim, hidden_dim=expert_spca_hidden, num_experts=4, top_k=2
        )
        self.clinical_gate = nn.Sequential(
            nn.Linear(clinical_out_dim, clinical_out_dim),
            nn.ReLU(),
            nn.Linear(clinical_out_dim, 4),
            nn.Sigmoid(),
        )
        self.stage_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(expert_spca_hidden, clinical_out_dim),
                    nn.ReLU(),
                    nn.Linear(clinical_out_dim, clinical_out_dim),
                    nn.LayerNorm(clinical_out_dim),
                )
                for _ in range(4)
            ]
        )
        self.cross_layers_group1 = nn.ModuleList(
            [
                nn.MultiheadAttention(clinical_out_dim, 8, batch_first=True)
                for _ in range(2)
            ]
        )
        self.cross_layers_group2 = nn.ModuleList(
            [
                nn.MultiheadAttention(clinical_out_dim, 8, batch_first=True)
                for _ in range(2)
            ]
        )
        self.cross_norms_group1 = nn.ModuleList(
            [nn.LayerNorm(clinical_out_dim) for _ in range(2)]
        )
        self.cross_norms_group2 = nn.ModuleList(
            [nn.LayerNorm(clinical_out_dim) for _ in range(2)]
        )
        self.final_mlp = nn.Sequential(
            nn.Linear(4 * clinical_out_dim, 2 * clinical_out_dim),
            nn.ReLU(),
            nn.Linear(2 * clinical_out_dim, num_classes),
        )
        self.num_resample_tokens = 196
        self.resample_queries = nn.Parameter(
            torch.randn(self.num_resample_tokens, expert_spca_hidden)
        )
        self.resample_attn = nn.MultiheadAttention(
            embed_dim=expert_spca_hidden, num_heads=8, batch_first=True
        )
        self.token_risk_head = nn.Linear(expert_spca_hidden, 1)

    def attention_polarization_loss(self, risk_prob):
        epsilon = 1e-8
        entropy = -torch.sum(risk_prob * torch.log(risk_prob + epsilon), dim=1)
        return entropy.mean()

    def stage_diversity_loss(self, stage_feats):
        loss = 0.0
        K = len(stage_feats)
        for i in range(K):
            zi = F.normalize(stage_feats[i], dim=1)
            for j in range(i + 1, K):
                zj = F.normalize(stage_feats[j], dim=1)
                cos_sim = (zi * zj).sum(dim=1)
                loss += (cos_sim**2).mean()
        return loss / (K * (K - 1) / 2)

    def forward(self, X, sex_idx, pathology_idx, tnm_idx, cont_vals):
        clinical_vec = self.clinical_encoder(sex_idx, pathology_idx, tnm_idx, cont_vals)

        gate = self.clinical_gate(clinical_vec)

        slide_outputs = []
        for per_X in X:
            x = self.compressor(per_X)

            x = self.expert_spca(x)

            B = x.shape[0]
            queries = self.resample_queries.unsqueeze(0).expand(B, -1, -1)
            x_resampled, _ = self.resample_attn(query=queries, key=x, value=x)
            slide_outputs.append(x_resampled)

        tokens = torch.stack(slide_outputs, dim=1).mean(dim=1)

        cls1 = tokens.mean(dim=1)
        cls2, _ = tokens.max(dim=1)
        cls3 = tokens.var(dim=1)

        token_risk = self.token_risk_head(tokens).squeeze(-1)
        risk_prob = torch.softmax(token_risk, dim=1)
        polar_loss = self.attention_polarization_loss(risk_prob)
        cls4 = torch.sum(tokens * risk_prob.unsqueeze(-1), dim=1)

        cls_list = [cls1, cls2, cls3, cls4]

        stage_feats = []

        for i, cls in enumerate(cls_list):
            cls = self.stage_proj[i](cls)
            stage_feats.append(cls)

        stage_tokens = torch.stack(stage_feats, dim=1)
        stage_gates = gate.unsqueeze(-1)
        gated_stage_tokens = stage_tokens * (1.0 + stage_gates)

        group_specs = [
            (
                0,
                2,
                self.cross_layers_group1,
                self.cross_norms_group1,
            ),
            (
                2,
                4,
                self.cross_layers_group2,
                self.cross_norms_group2,
            ),
        ]
        fused_group_tokens = []

        for start, end, layers, norms in group_specs:
            q = clinical_vec.unsqueeze(1)
            kv = gated_stage_tokens[:, start:end, :]

            for layer, norm in zip(layers, norms):
                q_input = q
                attn_out, _ = layer(q_input, kv, kv)
                q = norm(q_input + attn_out)

            group_context = q.expand(-1, end - start, -1)
            group_tokens = kv + group_context
            fused_group_tokens.append(group_tokens)

        fused_stage_tokens = torch.cat(fused_group_tokens, dim=1)

        fused_vec = fused_stage_tokens.flatten(start_dim=1)

        stage_div_loss = self.stage_diversity_loss(stage_feats)

        logits = self.final_mlp(fused_vec)

        return logits, stage_div_loss, polar_loss
