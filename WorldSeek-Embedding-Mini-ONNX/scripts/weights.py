"""Compare every desktop MatMulNBits initializer against the source checkpoint."""

import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.torch import load_file


def key(n):
    name = n.input[1].removesuffix(".codes")
    for short, full in [
        ("lm.", "language_model."),
        ("vision.", "vision_tower."),
        ("projector.", "embed_vision."),
    ]:
        if name.startswith(short):
            return full + name[len(short) :]
    raise ValueError(name)


def verify(source, root, mobile):
    sys.path.insert(0, str(source.resolve()))
    from worldseek_mini_codec import decode_entry, nibbles

    meta = json.loads((source / "lowbit.json").read_text())["entries"]
    saved = load_file(str(source / "model.safetensors"))
    results = {}
    if mobile:
        phone = onnx.load(mobile)
        phone_t = {t.name: t for t in phone.graph.initializer}
        by_key = {
            n.name.strip("/")
            .removesuffix("/MatMul.native34")
            .replace("/", ".")
            .replace("lm.", "language_model.", 1): n
            for n in phone.graph.node
            if n.op_type == "MatMulNBits"
        }
    seen = set()
    for filename in [
        "desktop-text-native34.onnx",
        "desktop-vision-native34-960x672.onnx",
    ]:
        path = root / filename
        onnx.checker.check_model(str(path))
        model = onnx.load(path)
        tensors = {t.name: t for t in model.graph.initializer}
        counts = Counter()
        phone_layers = 0
        for n in model.graph.node:
            assert n.op_type not in {"QuantizeLinear", "DequantizeLinear"}
            if n.op_type != "MatMulNBits":
                continue
            k = key(n)
            e = meta[k]
            codes, scales, zeros = decode_entry(e, saved)
            N, K = e["shape"]
            G = e["group"]
            attr = {a.name: a.i for a in n.attribute}
            assert n.domain == "com.microsoft" and (
                attr["K"],
                attr["N"],
                attr["bits"],
                attr["block_size"],
            ) == (K, N, 4, 128)
            zero = np.pad(zeros, ((0, 0), (0, zeros.shape[1] % 2)))
            expected = [
                nibbles(codes).reshape(N, K // G, G // 2),
                scales.float().numpy().reshape(N, K // G),
                zero[:, ::2] | (zero[:, 1::2] << 4),
            ]
            for name, w in zip(n.input[1:4], expected):
                actual = numpy_helper.to_array(tensors[name])
                assert actual.dtype == w.dtype and np.array_equal(actual, w), (k, name)
            if mobile and filename.startswith("desktop-text"):
                other = by_key[k]
                for name, old in zip(n.input[1:4], other.input[1:4]):
                    assert (
                        numpy_helper.to_array(tensors[name]).tobytes()
                        == numpy_helper.to_array(phone_t[old]).tobytes()
                    )
                phone_layers += 1
            assert k not in seen
            seen.add(k)
            counts[e["bits"]] += 1
        dims = lambda v: [
            d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim
        ]
        results[filename] = dict(
            linears_by_original_bits=counts,
            matched_mobile=phone_layers,
            inputs={i.name: dims(i) for i in model.graph.input},
            outputs={o.name: dims(o) for o in model.graph.output},
            opsets={o.domain: o.version for o in model.opset_import},
            qdq=0,
        )
    assert seen == {k for k, v in meta.items() if v["kind"] == "linear"}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--mobile-text", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.source, a.model_dir, a.mobile_text), indent=2))
