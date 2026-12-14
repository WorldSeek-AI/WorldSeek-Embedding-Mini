"""Pack the desktop text graph and its independent external tensor file."""

from pathlib import Path
import onnx
from onnx import helper, numpy_helper
from onnx.external_data_helper import set_external_data
import numpy as np


def compact_zeros(graph):
    # The fixed image grid contains no padding; its 2520 x 2520 additive mask is all zeros.
    for tensor in list(graph.graph.initializer):
        if (
            tensor.data_type != onnx.TensorProto.FLOAT
            or len(tensor.raw_data) < (1 << 20)
            or any(tensor.raw_data)
        ):
            continue
        shape = tensor.name + ".shape"
        graph.graph.initializer.append(
            numpy_helper.from_array(np.array(tensor.dims, dtype=np.int64), shape)
        )
        graph.graph.node.insert(
            0, helper.make_node("ConstantOfShape", [shape], [tensor.name])
        )
        graph.graph.initializer.remove(tensor)


def save_graph(graph, directory, name):
    directory = Path(directory)
    compact_zeros(graph)
    for node in graph.graph.node:
        if node.op_type == "MatMulNBits":
            node.name += ".native34"
    if name == "desktop-text-native34.onnx":
        blob = directory / "desktop-text-native34.weights"
        with blob.open("wb") as stream:
            packed = {
                key
                for node in graph.graph.node
                if node.op_type == "MatMulNBits"
                for key in node.input[1:4]
            }
            for t in graph.graph.initializer:
                if t.name in packed:
                    stream.write(bytes(-stream.tell() % 64))
                    offset = stream.tell()
                    stream.write(t.raw_data)
                    set_external_data(
                        t, blob.name, offset=offset, length=len(t.raw_data)
                    )
                    t.ClearField("raw_data")
    target = directory / name
    onnx.save(graph, target)
    onnx.checker.check_model(str(target))


def save_assets(source, destination):
    """Copy the trained token-table payloads and compress the release tokenizer."""
    import json
    import lzma
    import shutil
    import struct

    with (source / "model.safetensors").open("rb") as checkpoint:
        (header_length,) = struct.unpack("<Q", checkpoint.read(8))
        header = json.loads(checkpoint.read(header_length))
        data_start = 8 + header_length
        entry = json.loads((source / "lowbit.json").read_text())["entries"][
            "language_model.embed_tokens"
        ]
        key = entry["key"]
        columns = [
            key + ".codes",
            key + ".scales",
            key + ".zeros_packed",
            "dense.language_model.embed_tokens.special_ids",
            "dense.language_model.embed_tokens.special_values",
        ]
        ranges = [header[name]["data_offsets"] for name in columns]
        sizes = [end - start for start, end in ranges]
        (specials,) = header[columns[3]]["shape"]
        with (destination / "native-embedding.bin").open("wb") as output:
            output.write(
                struct.pack(
                    "<8s8Q",
                    b"WSME3V1\0",
                    *entry["shape"],
                    entry["group"],
                    entry["bits"],
                    specials,
                    *sizes[:3],
                )
            )
            for start, end in ranges:
                checkpoint.seek(data_start + start)
                output.write(checkpoint.read(end - start))
    packed_tokenizer = source / "tokenizer.json.xz"
    if packed_tokenizer.is_file():
        shutil.copyfile(packed_tokenizer, destination / packed_tokenizer.name)
    else:
        with (
            (source / "tokenizer.json").open("rb") as original,
            lzma.open(destination / "tokenizer.json.xz", "wb") as compressed,
        ):
            shutil.copyfileobj(original, compressed)
