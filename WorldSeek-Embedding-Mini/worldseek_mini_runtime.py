"""Load the native mixed 3/4-bit (format H: per-tensor group 128/256) safetensors of WorldSeek MINI (M6.6), preserving every trained codebook."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from worldseek_mini_codec import restore_tensors
from worldseek_mini_ops import gather, linear

FORMAT = "worldseek_mini_mixed34_H_v1"


def read_pack(folder):
    folder = Path(folder)
    meta = json.loads((folder / "lowbit.json").read_text())
    assert meta["format"] == FORMAT, meta["format"]
    path = folder / "model.safetensors"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(part)
    assert digest.hexdigest() == meta["model_safetensors_sha256"], "Weight checksum mismatch"
    return meta, restore_tensors(meta, load_file(str(path), device="cpu"))


class PackedLinear(torch.nn.Module):
    def __init__(self, packed, scales, zeros, n, k, group, device, return_bias=False):
        super().__init__()
        self.n, self.k, self.group, self.return_bias = n, k, int(group), return_bias
        self.register_buffer("packed", packed.to(device))
        self.register_buffer("scales", scales.to(device))
        self.register_buffer("zeros", zeros.to(device))

    def forward(self, x):
        result = linear(x, self.packed, self.scales, self.zeros, self.n, self.group)
        return (result, None) if self.return_bias else result


class PackedEmbedding(torch.nn.Module):
    def __init__(self, packed, scales, zeros, special_ids, special_values, group, device, scale_output=False):
        super().__init__()
        self.num_embeddings = packed.shape[0]
        self.embedding_dim = packed.shape[1] * 2
        self.padding_idx = 0
        self.group = int(group)
        self.register_buffer("packed", packed.to(device))
        self.register_buffer("scales", scales.to(device))
        self.register_buffer("zeros", zeros.to(device))
        self.register_buffer("special", special_values.to(device))
        lookup = torch.full((self.num_embeddings,), -1, dtype=torch.int32)
        lookup[special_ids.long()] = torch.arange(len(special_ids), dtype=torch.int32)
        self.register_buffer("lookup", lookup.to(device))
        self.weight = torch.nn.Parameter(torch.empty(0, device=device, dtype=special_values.dtype), requires_grad=False)
        self.scale = self.embedding_dim ** .5 if scale_output else 1.

    def forward(self, ids):
        return gather(ids, self.packed, self.scales, self.zeros, self.lookup, self.special, self.embedding_dim, self.group, self.scale)


def dequant(packed, scales, zeros, group):
    low, high = packed & 15, packed >> 4
    codes = torch.stack((low, high), -1).reshape(packed.shape[0], -1).float()
    return ((codes.reshape(packed.shape[0], -1, group) - zeros.float()[..., None]) * scales.float()[..., None]).reshape(codes.shape)
