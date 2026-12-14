"""Encode text, an image, or both with WorldSeek MINI with ONNX Runtime on desktop."""

import argparse
import json
import lzma
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
DESKTOP_LIMIT = 1024


def lookup(ids, path):
    """Read only the selected packed INT3 rows and reproduce BF16 rounding."""
    with path.open("rb") as stream:
        magic, rows, width, group, bits, special_count, nc, ns, nz = struct.unpack(
            "<8s8Q", stream.read(72)
        )
    if (magic, width, group, bits) != (b"WSME3V1\0", 512, 256, 3):
        raise ValueError("Unsupported MINI embedding table")
    row_bytes = width * bits // 8
    groups = width // group
    if (nc, ns, nz) != (rows * row_bytes, rows * groups * 2, rows * groups // 2):
        raise ValueError("Inconsistent embedding table metadata")
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    if len(raw) != 72 + nc + ns + nz + special_count * (8 + 2 * width):
        raise ValueError("Unexpected embedding table size")
    if np.any(ids < 0) or np.any(ids >= rows):
        raise ValueError("Token ID outside embedding vocabulary")
    codes = np.frombuffer(raw, np.uint8, count=nc, offset=72).reshape(rows, row_bytes)
    scales = np.frombuffer(raw, "<f2", count=ns // 2, offset=72 + nc).reshape(
        rows, groups
    )
    zeros = np.frombuffer(raw, np.uint8, count=nz, offset=72 + nc + ns)
    # Padding one byte on the right also handles the final 3-bit field in a row.
    packed = np.pad(codes[ids], ((0, 0), (0, 1))).astype(np.uint16)
    bit = np.arange(width) * bits
    byte = bit // 8
    pairs = packed[:, byte] | (packed[:, byte + 1] << 8)
    values = ((pairs >> (bit % 8)) & 7).astype(np.float32)
    g = ids[:, None] * groups + np.arange(groups)
    z = ((zeros[g // 2] >> ((g % 2) * 4)) & 15).astype(np.float32)
    vectors = (
        (values.reshape(-1, groups, group) - z[:, :, None])
        * scales[ids].astype(np.float32)[:, :, None]
    ).reshape(-1, width)
    u = vectors.view(np.uint32)
    u[:] = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    special_offset = 72 + nc + ns + nz
    special_ids = np.frombuffer(raw, "<i8", count=special_count, offset=special_offset)
    special_rows = np.frombuffer(
        raw,
        "<u2",
        count=special_count * width,
        offset=special_offset + 8 * special_count,
    ).reshape(-1, width)
    for token, row in zip(special_ids, special_rows):
        u[ids == token] = row.astype(np.uint32) << 16
    return vectors.reshape(1, len(ids), width)


@lru_cache(maxsize=1)
def load_tokenizer(root):
    with lzma.open(root / "tokenizer.json.xz", "rt", encoding="utf-8") as stream:
        return Tokenizer.from_str(stream.read())


def image_patches(image, size):
    with Image.open(image) as source:
        resized = ImageOps.contain(
            source.convert("RGB"), size, Image.Resampling.BICUBIC
        )
    width, height = size
    canvas = Image.new("RGB", size, (128, 128, 128))
    canvas.paste(
        resized, ((width - resized.width) // 2, (height - resized.height) // 2)
    )
    patches = (
        np.asarray(canvas)
        .reshape(height // 16, 16, width // 16, 16, 3)
        .transpose(0, 2, 1, 3, 4)
    )
    return patches.reshape(1, -1, 768).astype(np.float32) * np.float32(1 / 255)


def prepare(root, text="", image=None):
    body = (
        load_tokenizer(root).encode(text, add_special_tokens=False).ids if text else []
    )
    slots = 280 if image is not None else 0
    markers = [255999] + [258880] * slots + [258882] if slots else []
    body = body[: DESKTOP_LIMIT - len(markers) - 2]
    ids = np.asarray([2, *body, *markers, 1], dtype=np.int64)
    x = lookup(ids, root / "native-embedding.bin")
    pixels = image_patches(image, (960, 672)) if slots else None
    return x, np.ones((1, len(ids)), dtype=np.int64), pixels, len(body) + 2


PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "dml": "DmlExecutionProvider",
}


def session(path, provider, threads=None, profile=None):
    import onnxruntime as ort

    ep = PROVIDERS[provider]
    if ep not in ort.get_available_providers():
        raise RuntimeError(
            f"{ep} unavailable. Installed providers: {ort.get_available_providers()}"
        )
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    if provider == "dml":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if profile is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile)
    sess = ort.InferenceSession(str(path), opts, providers=[ep])
    if sess.get_providers()[0] != ep:
        raise RuntimeError(f"Failed to initialize {ep}: {sess.get_providers()}")
    sess.disable_fallback()
    return sess


@lru_cache(maxsize=4)
def model_session(root, name, provider):
    return session(root / name, provider)


TEXT = "desktop-text-native34.onnx"
VISION = "desktop-vision-native34-960x672.onnx"


def encode(root, text="", image=None, provider="cpu"):
    x, mask, pixels, start = prepare(root, text, image)
    if pixels is not None:
        (slots,) = model_session(root, VISION, provider).run(
            ["visual_slots"], {"pixel_values": pixels}
        )
        x[:, start : start + 280] = slots
    (vector,) = model_session(root, TEXT, provider).run(
        ["embedding"], {"inputs_embeds": x, "attention_mask": mask}
    )
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid output vector")
    return vector[0] / norm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--provider", choices=PROVIDERS, default="cpu")
    p.add_argument("--text", default="")
    p.add_argument("--image", type=Path)
    p.add_argument("--model-dir", type=Path, default=ROOT)
    args = p.parse_args()
    if not args.text and args.image is None:
        p.error("provide --text, --image, or both")
    print(
        json.dumps(
            encode(args.model_dir, args.text, args.image, args.provider).tolist()
        )
    )


if __name__ == "__main__":
    main()
