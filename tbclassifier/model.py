"""Frozen UNI feature extractor + lightweight budding head."""
from __future__ import annotations

import torch
import torch.nn as nn


def expand_conv_in_channels(conv: nn.Conv2d, new_in: int, init: str = "mean") -> nn.Conv2d:
    new = nn.Conv2d(new_in, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, bias=conv.bias is not None)
    new.weight.data[:, :3] = conv.weight.data
    if init == "mean":
        new.weight.data[:, 3:] = conv.weight.data.mean(dim=1, keepdim=True)
    else:
        new.weight.data[:, 3:] = 0.0
    if conv.bias is not None:
        new.bias.data.copy_(conv.bias.data)
    return new


def remap_swin_official_state(state: dict) -> dict:
    """Microsoft-official Swin -> timm Swin key remap (downsample shifted +1 stage)."""
    remap = {}
    for k, v in state.items():
        if k.startswith("layers."):
            idx = int(k.split(".")[1])
            rest = ".".join(k.split(".")[2:])
            if rest.startswith("downsample."):
                remap[f"layers.{idx + 1}." + rest] = v
                continue
        remap[k] = v
    return remap


def _load_swin_state(backbone, state):
    ms = backbone.state_dict()
    filtered = {k: v for k, v in state.items() if k in ms and v.shape == ms[k].shape}
    skipped = len(state) - len(filtered)
    missing, unexpected = backbone.load_state_dict(filtered, strict=False)
    print(f"[model] Swin weights: missing={len(missing)} unexpected={len(unexpected)} "
          f"shape-skipped={skipped}")


class FeatureExtractor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        import timm

        self.vit = timm.create_model(cfg["model"].get("uni_backbone", "vit_large_patch16_224"), pretrained=False,
                                     num_classes=0, init_values=1e-5)
        ckpt = cfg["model"]["uni_ckpt"]
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = sd.get("model", sd) if isinstance(sd, dict) else sd
        missing, unexpected = self.vit.load_state_dict(state, strict=True)
        print(f"[model] UNI weights: missing={len(missing)} unexpected={len(unexpected)}")
        in_channels = int(cfg["model"]["in_channels"])
        if in_channels != 3:
            self.vit.patch_embed.proj = expand_conv_in_channels(self.vit.patch_embed.proj, in_channels)
        for p in self.vit.parameters():
            p.requires_grad = False
        self.vit.eval()
        self.embed_dim = int(self.vit.embed_dim)

    @torch.no_grad()
    def forward(self, x):
        return self.vit.forward_features(x)[:, 0]  # [B, 1024] CLS


class SwinFeatureExtractor(nn.Module):
    """Frozen Swin (pretrained, 4-channel) -> global average pooled feature."""

    def __init__(self, cfg):
        super().__init__()
        import timm

        self.backbone = timm.create_model(cfg["model"]["backbone"], pretrained=False,
                                          num_classes=0, img_size=int(cfg["model"]["img_size"]))
        ckpt = cfg["model"].get("swin_ckpt")
        if ckpt:
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            state = remap_swin_official_state(sd.get("model", sd) if isinstance(sd, dict) else sd)
            _load_swin_state(self.backbone, state)
        in_channels = int(cfg["model"]["in_channels"])
        if in_channels != 3:
            self.backbone.patch_embed.proj = expand_conv_in_channels(
                self.backbone.patch_embed.proj, in_channels)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        self.embed_dim = int(self.backbone.num_features)

    @torch.no_grad()
    def forward(self, x):
        x = self.backbone.patch_embed(x)
        for layer in self.backbone.layers:
            x = layer(x)
        norm = getattr(self.backbone, "norm", None)
        if norm is not None:
            x = norm(x)
        return x.mean(dim=(1, 2))  # [B, num_features]


class SwinClassifier(nn.Module):
    """Trainable Swin (4-channel) + SupCon projection/MLP head."""

    def __init__(self, cfg, load_pretrained=True):
        super().__init__()
        import timm

        self.backbone = timm.create_model(cfg["model"]["backbone"], pretrained=False,
                                          num_classes=0, img_size=int(cfg["model"]["img_size"]))
        ckpt = cfg["model"].get("swin_ckpt")
        if ckpt and load_pretrained:
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            state = remap_swin_official_state(sd.get("model", sd) if isinstance(sd, dict) else sd)
            _load_swin_state(self.backbone, state)
        in_channels = int(cfg["model"]["in_channels"])
        if in_channels != 3:
            self.backbone.patch_embed.proj = expand_conv_in_channels(
                self.backbone.patch_embed.proj, in_channels)
        self.head = ProjectionHead(in_dim=int(self.backbone.num_features),
                                   hidden=int(cfg["model"]["hidden_dim"]))

    def _features(self, x):
        x = self.backbone.patch_embed(x)
        for layer in self.backbone.layers:
            x = layer(x)
        norm = getattr(self.backbone, "norm", None)
        if norm is not None:
            x = norm(x)
        return x.mean(dim=(1, 2))  # [B, num_features]

    def forward(self, x):
        return self.head(self._features(x))  # (logits, z)


class BuddingHead(nn.Module):
    def __init__(self, in_dim=1024, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, f):
        return self.net(f).squeeze(-1)


class ProjectionHead(nn.Module):
    """Trainable projection (for SupCon) + classifier."""

    def __init__(self, in_dim=1024, hidden=256):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, f):
        z = self.proj(f)  # [B, hidden]
        logits = self.head(z).squeeze(-1)
        return logits, z
