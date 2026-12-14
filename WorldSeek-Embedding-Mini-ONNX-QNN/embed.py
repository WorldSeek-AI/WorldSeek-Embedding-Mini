"""Encode text, a JPEG or both using the WorldSeek MINI 70-slot ONNX export."""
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
POSITIONS = 128
IMAGE_SLOTS = 70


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
    scales = np.frombuffer(raw, "<f2", count=ns//2, offset=72+nc).reshape(rows, groups)
    zeros = np.frombuffer(raw, np.uint8, count=nz, offset=72+nc+ns)
    # Padding one byte on the right also handles the final 3-bit field in a row.
    packed = np.pad(codes[ids], ((0, 0), (0, 1))).astype(np.uint16)
    bit = np.arange(width) * bits
    byte = bit // 8
    pairs = packed[:, byte] | (packed[:, byte+1] << 8)
    values = ((pairs >> (bit % 8)) & 7).astype(np.float32)
    g = ids[:, None] * groups + np.arange(groups)
    z = ((zeros[g//2] >> ((g % 2)*4)) & 15).astype(np.float32)
    vectors = ((values.reshape(-1, groups, group) - z[:, :, None])
               * scales[ids].astype(np.float32)[:, :, None]).reshape(-1, width)
    u = vectors.view(np.uint32)
    u[:] = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000
    special_offset = 72 + nc + ns + nz
    special_ids = np.frombuffer(raw, "<i8", count=special_count, offset=special_offset)
    special_rows = np.frombuffer(raw, "<u2", count=special_count*width,
                                 offset=special_offset+8*special_count).reshape(-1, width)
    for token, row in zip(special_ids, special_rows):
        u[ids == token] = row.astype(np.uint32) << 16
    return vectors.reshape(1, len(ids), width)


@lru_cache(maxsize=1)
def load_tokenizer(root):
    with lzma.open(root / "tokenizer.json.xz", "rt", encoding="utf-8") as stream:
        return Tokenizer.from_str(stream.read())


def prepare(root, text, image):
    tokenizer = load_tokenizer(root)
    body = tokenizer.encode(text, add_special_tokens=False).ids if text else []
    markers = [255999] + [258880] * IMAGE_SLOTS + [258882] if image else []
    body = body[:POSITIONS - len(markers) - 2]
    tokens = [2, *body, *markers, 1]
    ids = np.zeros(POSITIONS, dtype=np.int64)
    ids[:len(tokens)] = tokens
    mask = np.zeros((1, POSITIONS), dtype=np.int64)
    mask[0, :len(tokens)] = 1
    embeddings = lookup(ids, root / "native-embedding.bin")
    pixels = None
    if image:
        with Image.open(image) as source:
            resized = ImageOps.contain(source.convert("RGB"), (480, 336), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (480, 336), (128, 128, 128))
        canvas.paste(resized, ((480 - resized.width)//2, (336 - resized.height)//2))
        patches = np.asarray(canvas).reshape(21, 16, 30, 16, 3).transpose(0, 2, 1, 3, 4)
        pixels = patches.reshape(1, 630, 768).astype(np.float32) * np.float32(1 / 255)
    return embeddings, mask, pixels, len(body)+2 if image else 0


def session(path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def cpu_embed(root, embeddings, mask, pixels, start):
    if pixels is not None:
        slots, = session(root / "vision70-native34.onnx").run(["visual_slots"], {"pixel_values": pixels})
        embeddings[0, start:start+IMAGE_SLOTS] = slots
    output, = session(root / "text-body-native34.onnx").run(
        ["embedding"], {"inputs_embeds": embeddings, "attention_mask": mask})
    vector = output.reshape(768)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid output vector")
    return vector / norm


def write_input(stream, embeddings, mask, pixels, start):
    stream.write(struct.pack("<8sI", b"WSMINI70", start))
    stream.write(mask.astype("<i8", copy=False).tobytes())
    stream.write(embeddings.astype("<f4", copy=False).tobytes())
    if pixels is not None:
        stream.write(pixels.astype("<f4", copy=False).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="", help="Text, including any required retrieval prompt")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prepare-for-android", type=Path, metavar="INPUT.bin",
                        help="Write preprocessed input tensors for qnn_embed.cpp")
    parser.add_argument("--model-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    if not args.text and not args.image:
        parser.error("provide --text, --image, or both")
    embeddings, mask, pixels, start = prepare(args.model_dir, args.text, args.image)
    if args.prepare_for_android:
        with args.prepare_for_android.open("wb") as stream:
            write_input(stream, embeddings, mask, pixels, start)
    else:
        print(json.dumps(cpu_embed(args.model_dir, embeddings, mask, pixels, start).tolist()))


if __name__ == "__main__":
    main()
