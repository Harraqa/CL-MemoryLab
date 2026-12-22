"""Frozen DINOv2 ViT-S/14 inference, using only the project's PyTorch dependency.

Weights: Meta AI, https://github.com/facebookresearch/dinov2 (Apache-2.0).
Only the CLS embedding is used. No external classifier or CIFAR tuning.
"""

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DIM = 384
PATCH = 14
URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
FILENAME = URL.rsplit("/", 1)[1]
WEIGHTS_HASH = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def get_weights(directory):
    """Fetch only a missing encoder. Verify the official file before installation."""
    path = Path(directory) / FILENAME
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            URL, str(path), hash_prefix=WEIGHTS_HASH, progress=False
        )
    return path


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.proj = nn.Linear(DIM, DIM)

    def forward(self, x):
        batch, length, _ = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, 6, 64).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attended.transpose(1, 2).reshape(batch, length, DIM))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = Attention()
        self.ls1 = nn.Module()
        self.ls1.gamma = nn.Parameter(torch.ones(DIM))
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(DIM, DIM * 4)
        self.mlp.fc2 = nn.Linear(DIM * 4, DIM)
        self.ls2 = nn.Module()
        self.ls2.gamma = nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        x = x + self.ls1.gamma * self.attn(self.norm1(x))
        h = self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return x + self.ls2.gamma * h


class FrozenEncoder(nn.Module):
    def __init__(self, path, side):
        super().__init__()
        if side % PATCH:
            raise ValueError("Choose a multiple of the patch size 14.")
        self.side = side
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, DIM, PATCH, stride=PATCH)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1370, DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, DIM))
        self.blocks = nn.Sequential(*(Block() for _ in range(12)))
        self.norm = nn.LayerNorm(DIM, eps=1e-6)
        with Path(path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_HASH:
                raise ValueError(
                    "Unexpected DINOv2 weight file. Check the original download."
                )
            stream.seek(0)
            self.load_state_dict(
                torch.load(stream, map_location="cpu", weights_only=True)
            )
        self.eval().requires_grad_(False)
        grid = side // PATCH
        features = self.pos_embed[:, 1:]
        width = math.isqrt(features.shape[1])
        positions = features.transpose(1, 2).reshape(1, DIM, width, width)
        scale = (grid + 0.1) / width
        positions = F.interpolate(
            positions, scale_factor=scale, mode="bicubic", align_corners=False
        )
        self.register_buffer(
            "positions",
            torch.cat([self.pos_embed[:, :1], positions.flatten(2).transpose(1, 2)], 1),
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def resize(self, rgb):
        """NCHW uint8 RGB input to floating point [0,1] at the inference size."""
        return F.interpolate(
            rgb.float() / 255,
            (self.side, self.side),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp_(0, 1)

    @torch.inference_mode()
    def forward(self, rgb):
        x = self.resize(rgb)
        x = self.patch_embed.proj((x - self.mean) / self.std).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1)
        return self.norm(self.blocks(tokens + self.positions)[:, 0])
