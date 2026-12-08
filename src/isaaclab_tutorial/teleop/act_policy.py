"""双腕 SO-ARM101 用の 3 カメラ対応 ACT（Action Chunking with Transformers）ポリシー。

Tesla T4（VRAM 15 GB）環境でも学習・60 Hz シミュレーション推論が余裕で回るよう、
ResNet18 視覚エンコーダ＋Transformer Encoder-Decoder＋CVAE 潜在変数で構成し、
``chunk_size`` ステップ分の 12 次元絶対目標関節角を一括予測する。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class BimanualACTConfig:
    """双腕 ACT モデルのハイパーパラメータ設定。"""

    state_dim: int = 12
    action_dim: int = 12
    chunk_size: int = 30  # 60 Hz で 0.5 秒分のアクションチャンク
    camera_names: tuple[str, ...] = ("overhead", "left_wrist", "right_wrist")
    image_size: tuple[int, int] = (240, 320)  # (H, W)
    d_model: int = 256
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    pretrained_backbone: bool = False  # オフライン環境でも動作するよう既定 False（学習時に --pretrained で有効化可）
    control_hz: int = 60


def _sinusoidal_pos_encoding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros((length, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class _ResNet18FeatureExtractor(nn.Module):
    """ResNet18 から空間特徴マップ（[B, 512, H/32, W/32]）を抽出する軽量バックボーン。"""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        net = resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.out_channels = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class BimanualACTPolicy(nn.Module):
    """3 カメラ RGB＋12 次元関節状態から 12 次元アクションチャンクを予測する ACT モデル。"""

    def __init__(self, cfg: BimanualACTConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # カメラ間でバックボーンを共有して VRAM を大幅に節約（T4 15GB 最適化）
        self.backbone = _ResNet18FeatureExtractor(pretrained=cfg.pretrained_backbone)
        self.cam_proj = nn.Conv2d(self.backbone.out_channels, cfg.d_model, kernel_size=1)
        self.cam_id_embed = nn.Embedding(max(len(cfg.camera_names), 1), cfg.d_model)

        self.state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.latent_to_model = nn.Linear(cfg.latent_dim, cfg.d_model)

        # CVAE エンコーダ（学習時のみアクションチャンクから潜在変数 z の分布を推定）
        self.cvae_cls = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.cvae_state_proj = nn.Linear(cfg.state_dim, cfg.d_model)
        self.cvae_action_proj = nn.Linear(cfg.action_dim, cfg.d_model)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=2, enable_nested_tensor=False)
        self.cvae_mu = nn.Linear(cfg.d_model, cfg.latent_dim)
        self.cvae_logvar = nn.Linear(cfg.d_model, cfg.latent_dim)

        # メイン Transformer（観測トークン群 → チャンククエリへクロスアテンション）
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_encoder_layers, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_decoder_layers)
        self.query_embed = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.d_model) * 0.02)
        self.action_head = nn.Linear(cfg.d_model, cfg.action_dim)

        # 正規化統計（チェックポイントに自動同梱）
        self.register_buffer("state_mean", torch.zeros(cfg.state_dim))
        self.register_buffer("state_std", torch.ones(cfg.state_dim))
        self.register_buffer("action_mean", torch.zeros(cfg.action_dim))
        self.register_buffer("action_std", torch.ones(cfg.action_dim))
        self.register_buffer("img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def set_norm_stats(
        self,
        state_mean: np.ndarray | torch.Tensor,
        state_std: np.ndarray | torch.Tensor,
        action_mean: np.ndarray | torch.Tensor,
        action_std: np.ndarray | torch.Tensor,
    ) -> None:
        self.state_mean.copy_(torch.as_tensor(state_mean, dtype=torch.float32))
        self.state_std.copy_(torch.as_tensor(state_std, dtype=torch.float32).clamp_min(1.0e-3))
        self.action_mean.copy_(torch.as_tensor(action_mean, dtype=torch.float32))
        self.action_std.copy_(torch.as_tensor(action_std, dtype=torch.float32).clamp_min(1.0e-3))

    def _encode_images(self, images: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens: list[torch.Tensor] = []
        for cam_idx, cam_name in enumerate(self.cfg.camera_names):
            if cam_name not in images:
                continue
            x = images[cam_name]
            if x.dtype == torch.uint8:
                x = x.float() / 255.0
            if x.ndim == 4 and x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2).contiguous()
            if (x.shape[2], x.shape[3]) != tuple(self.cfg.image_size):
                x = F.interpolate(x, size=self.cfg.image_size, mode="bilinear", align_corners=False)
            x = (x - self.img_mean) / self.img_std
            feat = self.cam_proj(self.backbone(x))  # [B, D, H', W']
            bsz, dim, fh, fw = feat.shape
            seq = feat.flatten(2).transpose(1, 2)  # [B, H'*W', D]
            pe = _sinusoidal_pos_encoding(fh * fw, dim, feat.device).unsqueeze(0)
            cam_emb = self.cam_id_embed.weight[cam_idx].view(1, 1, dim)
            tokens.append(seq + pe + cam_emb)
        if not tokens:
            raise ValueError(f"入力画像辞書にカメラ {self.cfg.camera_names} が含まれていません。")
        return torch.cat(tokens, dim=1)

    def forward(
        self,
        state: torch.Tensor,
        images: dict[str, torch.Tensor],
        actions: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """正規化済み入力でアクションチャンク ``[B, chunk_size, action_dim]`` を予測する。"""
        bsz = state.shape[0]
        device = state.device

        norm_state = (state - self.state_mean) / self.state_std

        mu: torch.Tensor | None = None
        logvar: torch.Tensor | None = None
        if actions is not None:
            norm_actions = (actions - self.action_mean) / self.action_std
            cls_tok = self.cvae_cls.expand(bsz, -1, -1)
            st_tok = self.cvae_state_proj(norm_state).unsqueeze(1)
            act_tok = self.cvae_action_proj(norm_actions)
            cvae_in = torch.cat([cls_tok, st_tok, act_tok], dim=1)
            cvae_in = cvae_in + _sinusoidal_pos_encoding(cvae_in.shape[1], self.cfg.d_model, device).unsqueeze(0)
            src_key_padding_mask: torch.Tensor | None = None
            if action_mask is not None:
                prefix_valid = torch.zeros((bsz, 2), dtype=torch.bool, device=device)
                act_pad = action_mask <= 0.5
                src_key_padding_mask = torch.cat([prefix_valid, act_pad], dim=1)
            cvae_out = self.cvae_encoder(cvae_in, src_key_padding_mask=src_key_padding_mask)[:, 0]
            mu = self.cvae_mu(cvae_out)
            logvar = self.cvae_logvar(cvae_out).clamp(-10.0, 2.0)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = torch.zeros((bsz, self.cfg.latent_dim), device=device, dtype=state.dtype)

        z_tok = self.latent_to_model(z).unsqueeze(1)
        state_tok = self.state_proj(norm_state).unsqueeze(1)
        img_toks = self._encode_images(images)

        src = torch.cat([z_tok, state_tok, img_toks], dim=1)
        memory = self.encoder(src)

        queries = self.query_embed.expand(bsz, -1, -1)
        queries = queries + _sinusoidal_pos_encoding(self.cfg.chunk_size, self.cfg.d_model, device).unsqueeze(0)
        dec_out = self.decoder(queries, memory)
        pred_norm_actions = self.action_head(dec_out)
        return pred_norm_actions, mu, logvar

    def compute_loss(
        self,
        state: torch.Tensor,
        images: dict[str, torch.Tensor],
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pred_norm, mu, logvar = self.forward(state, images, actions=actions, action_mask=action_mask)
        target_norm = (actions - self.action_mean) / self.action_std
        l1_elem = F.l1_loss(pred_norm, target_norm, reduction="none")
        if action_mask is not None:
            mask = action_mask.unsqueeze(-1).to(dtype=l1_elem.dtype)
            l1 = (l1_elem * mask).sum() / mask.sum().clamp_min(1.0) / self.cfg.action_dim
        else:
            l1 = l1_elem.mean()

        assert mu is not None and logvar is not None
        # 本家 ACT 準拠: latent_dim 方向は sum、バッチ方向で mean（mean のみだと KL が 1/32 になり z へ過依存しやすい）
        kl = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        total = l1 + self.cfg.kl_weight * kl
        return {
            "loss": total,
            "l1": l1.detach(),
            "kl": kl.detach(),
            "mu_abs": mu.detach().abs().mean(),
        }

    @torch.inference_mode()
    def predict_chunk(self, state: torch.Tensor, images: dict[str, torch.Tensor]) -> torch.Tensor:
        """推論モードで実スケール（rad）のアクションチャンク ``[B, chunk_size, 12]`` を返す。"""
        pred_norm, _, _ = self.forward(state, images, actions=None)
        return pred_norm * self.action_std + self.action_mean


class ActionChunkRunner:
    """推論時の Action Chunking および Temporal Ensemble を担当するヘルパー。"""

    def __init__(
        self,
        policy: BimanualACTPolicy,
        *,
        query_interval: int = 15,
        temporal_ensemble: bool = True,
        ensemble_k: float = 0.05,
    ) -> None:
        self.policy = policy
        self.chunk_size = policy.cfg.chunk_size
        self.query_interval = max(1, min(int(query_interval), self.chunk_size))
        self.temporal_ensemble = bool(temporal_ensemble)
        self.ensemble_k = float(ensemble_k)
        self._step = 0
        self._cached_chunk: torch.Tensor | None = None
        self._chunk_offset = 0
        self._history: deque[tuple[int, torch.Tensor]] = deque()

    def reset(self) -> None:
        self._step = 0
        self._cached_chunk = None
        self._chunk_offset = 0
        self._history.clear()

    @torch.inference_mode()
    def select_action(self, state: torch.Tensor, images: dict[str, torch.Tensor]) -> torch.Tensor:
        """現在ステップの 12 次元アクション ``[1, 12]`` を返す。"""
        if self.temporal_ensemble:
            if self._step % self.query_interval == 0 or not self._history:
                chunk = self.policy.predict_chunk(state, images)[0]  # [K, 12]
                self._history.append((self._step, chunk))
            # 期限切れの古いチャンクを削除
            while self._history and (self._step - self._history[0][0]) >= self.chunk_size:
                self._history.popleft()

            preds: list[torch.Tensor] = []
            for start_step, chunk in self._history:
                offset = self._step - start_step
                if 0 <= offset < self.chunk_size:
                    preds.append(chunk[offset])
            stacked = torch.stack(preds, dim=0)  # [M, 12]（古い予測→新しい予測の順）
            # 本家 ACT 準拠: exp(-k * i) で古いチャンク（i=0）ほど高い重みを与え、軌跡の急変を抑える
            indices = torch.arange(len(preds), device=stacked.device, dtype=stacked.dtype)
            weights = torch.exp(-self.ensemble_k * indices)
            weights = weights / weights.sum()
            action = (stacked * weights.unsqueeze(-1)).sum(dim=0, keepdim=True)
            self._step += 1
            return action

        if self._cached_chunk is None or self._chunk_offset >= self.query_interval:
            self._cached_chunk = self.policy.predict_chunk(state, images)[0]
            self._chunk_offset = 0
        action = self._cached_chunk[self._chunk_offset : self._chunk_offset + 1]
        self._chunk_offset += 1
        self._step += 1
        return action


def save_act_checkpoint(
    path: str | Path,
    policy: BimanualACTPolicy,
    *,
    step: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "isaaclab_bimanual_act_v1",
        "step": int(step),
        "config": asdict(policy.cfg),
        "state_dict": policy.state_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, out)
    return out


def load_act_checkpoint(path: str | Path, device: str | torch.device = "cuda") -> tuple[BimanualACTPolicy, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg_dict = dict(payload["config"])
    cfg_dict["camera_names"] = tuple(cfg_dict["camera_names"])
    cfg_dict["image_size"] = tuple(cfg_dict["image_size"])
    cfg_dict["pretrained_backbone"] = False  # 重みは state_dict から復元するためネット接続不要
    cfg = BimanualACTConfig(**cfg_dict)
    policy = BimanualACTPolicy(cfg).to(device)
    policy.load_state_dict(payload["state_dict"])
    policy.eval()
    return policy, payload
