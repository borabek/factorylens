"""Frozen ImageNet backbones that return intermediate feature maps.

Nothing here is trained. The RGB detector compares patch features of a test
image with patch features of normal training images, so all it needs from the
network is a good local description at a few resolutions.

Besides the torchvision ResNets there are two self-supervised DINO vision
transformers (Caron et al. 2021), loaded through timm (the ``dino`` extra).
Their layers are named ``block1`` to ``block12``; each returns its patch
tokens as a feature map, after the model's final layer norm as in DINO's own
``get_intermediate_layers``. With 8-pixel patches a 224-pixel image gives the
same 28 x 28 grid as WideResNet's layer2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torchvision
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LAYERS = ("layer1", "layer2", "layer3", "layer4")

_ARCHS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1),
    "wide_resnet50_2": (
        torchvision.models.wide_resnet50_2,
        torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1,
    ),
}

# DINO ViTs: our name -> timm model name
_VITS = {
    "dino_vits8": "vit_small_patch8_224.dino",
    "dino_vitb8": "vit_base_patch8_224.dino",
}
VIT_BLOCKS = tuple(f"block{i}" for i in range(1, 13))


def default_layers(arch: str) -> tuple[str, ...]:
    """Layer2 and layer3 for a ResNet, the last block for a DINO ViT."""
    return ("block12",) if arch in _VITS else ("layer2", "layer3")


def archs() -> list[str]:
    return sorted([*_ARCHS, *_VITS])


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class Backbone(nn.Module):
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(
        self,
        arch: str = "wide_resnet50_2",
        layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if arch not in _ARCHS and arch not in _VITS:
            raise ValueError(f"unknown arch {arch!r}, expected one of {archs()}")
        names = VIT_BLOCKS if arch in _VITS else LAYERS
        unknown = set(layers) - set(names)
        if unknown:
            raise ValueError(f"unknown layers {sorted(unknown)} for {arch}")
        # keep only the blocks up to the deepest layer we need
        deepest = max(names.index(name) for name in layers)
        self.vit: Any = None
        if arch in _VITS:
            import timm  # optional dependency

            vit: Any = timm.create_model(_VITS[arch], pretrained=pretrained, dynamic_img_size=True)
            vit.blocks = vit.blocks[: deepest + 1]
            vit.head = nn.Identity()
            self.vit = vit
            self.blocks = nn.ModuleDict()
        else:
            build, weights = _ARCHS[arch]
            net = build(weights=weights if pretrained else None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.blocks = nn.ModuleDict(
                {name: getattr(net, name) for name in LAYERS[: deepest + 1]}
            )
        self.layers = tuple(layers)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """(B, 3, H, W) float in [0, 1] -> {layer name: (B, C, h, w)}."""
        x = (images - self.mean) / self.std
        if self.vit is not None:
            return self._vit_forward(x)
        x = self.stem(x)
        out = {}
        for name, block in self.blocks.items():
            x = block(x)
            if name in self.layers:
                out[name] = x
        return out

    def _vit_forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        vit = self.vit
        assert vit is not None
        h, w = (
            x.shape[-2] // vit.patch_embed.patch_size[0],
            x.shape[-1] // vit.patch_embed.patch_size[1],
        )
        x = vit.norm_pre(vit.patch_drop(vit._pos_embed(vit.patch_embed(x))))
        out = {}
        for i, block in enumerate(vit.blocks):
            x = block(x)
            name = f"block{i + 1}"
            if name in self.layers:
                tokens = vit.norm(x)[:, vit.num_prefix_tokens :]
                out[name] = tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w)
        return out


def to_batch(images: Sequence[np.ndarray]) -> torch.Tensor:
    """List of (H, W, 3) uint8 arrays of equal size -> (B, 3, H, W) float in [0, 1]."""
    stacked = np.stack(images).astype(np.float32) / 255.0
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()
