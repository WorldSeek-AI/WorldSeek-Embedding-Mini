"""Lossless storage of trained 3/4-bit codebooks (MINI format H, per-tensor group size). Never re-quantizes weights.
Disk: codes uint3-le (8 codes -> 3 bytes) or uint4-le (2 per byte), FP16 scales [rows, cols/group],
zero points uint4 packed flat. Runtime: raw codes as nibbles (low | high << 4) for the Triton kernels."""
import numpy as np
import torch


def pack3(values):
    v = np.ascontiguousarray(values, dtype=np.uint8)
    shape = v.shape
    assert shape[-1] % 8 == 0 and int(v.max()) < 8
    a = v.reshape(-1, 8)
    out = np.empty((len(a), 3), dtype=np.uint8)
    out[:, 0] = a[:, 0] | (a[:, 1] << 3) | (a[:, 2] << 6)
    out[:, 1] = (a[:, 2] >> 2) | (a[:, 3] << 1) | (a[:, 4] << 4) | (a[:, 5] << 7)
    out[:, 2] = (a[:, 5] >> 1) | (a[:, 6] << 2) | (a[:, 7] << 5)
    return out.reshape(*shape[:-1], shape[-1] * 3 // 8)


def unpack3(packed, shape):
    b = np.ascontiguousarray(packed, dtype=np.uint8).reshape(-1, 3)
    out = np.empty((len(b), 8), dtype=np.uint8)
    out[:, 0] = b[:, 0] & 7
    out[:, 1] = (b[:, 0] >> 3) & 7
    out[:, 2] = ((b[:, 0] >> 6) | (b[:, 1] << 2)) & 7
    out[:, 3] = (b[:, 1] >> 1) & 7
    out[:, 4] = (b[:, 1] >> 4) & 7
    out[:, 5] = ((b[:, 1] >> 7) | (b[:, 2] << 1)) & 7
    out[:, 6] = (b[:, 2] >> 2) & 7
    out[:, 7] = (b[:, 2] >> 5) & 7
    return out.reshape(shape)


def pack4flat(values):
    a = np.ascontiguousarray(values, dtype=np.uint8).reshape(-1)
    assert int(a.max()) < 16
    if len(a) % 2:
        a = np.pad(a, (0, 1))
    return a[::2] | (a[1::2] << 4)


def unpack4flat(values, shape):
    a = np.ascontiguousarray(values, dtype=np.uint8).reshape(-1)
    b = np.empty(len(a) * 2, dtype=np.uint8)
    b[::2] = a & 15
    b[1::2] = a >> 4
    return b[:int(np.prod(shape))].reshape(shape)


def nibbles(raw):
    """raw codes uint8 [rows, cols] -> runtime nibbles uint8 [rows, cols/2] (even column in the low nibble)."""
    raw = np.ascontiguousarray(raw, dtype=np.uint8)
    assert raw.shape[1] % 2 == 0
    return np.ascontiguousarray(raw[:, ::2] | (raw[:, 1::2] << 4))


def decode_entry(entry, stored):
    """-> (raw codes uint8 [rows, cols], scales fp16 [rows, cols/group], zeros uint8 [rows, cols/group])"""
    key, shape, zshape = entry["key"], entry["shape"], entry["zero_shape"]
    zero = unpack4flat(stored[key + ".zeros_packed"].numpy(), zshape)
    enc = stored[key + ".codes"].numpy()
    raw = unpack3(enc, shape) if entry["bits"] == 3 else unpack4flat(enc, shape)
    assert int(raw.max()) < (1 << entry["bits"]) and int(zero.max()) < (1 << entry["bits"])
    assert zshape[1] * entry["group"] == shape[1]
    return raw, stored[key + ".scales"], zero


def restore_tensors(meta, stored):
    result = {k: v for k, v in stored.items() if k.startswith("dense.")}
    for entry in meta["entries"].values():
        raw, scales, zero = decode_entry(entry, stored)
        key = entry["key"]
        result[key + ".packed"] = torch.from_numpy(nibbles(raw))
        result[key + ".scales"] = scales
        result[key + ".zeros"] = torch.from_numpy(np.ascontiguousarray(zero))
    return result
