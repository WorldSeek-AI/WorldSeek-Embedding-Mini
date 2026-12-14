"""Export the desktop FP32-activation graphs from the released MINI SafeTensors using its trained codes."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from accelerate import init_empty_weights
from pack_graph import save_assets, save_graph
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.onnx.symbolic_helper import parse_args
from transformers import AutoConfig, AutoModel


class NBits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, codes, scales, zeros, width, rows, group):
        # The legacy tracer only needs the output shape. symbolic emits the real operator.
        return x.new_zeros((*x.shape[:-1], rows))

    @staticmethod
    @parse_args("v", "v", "v", "v", "i", "i", "i")
    def symbolic(g, x, codes, scales, zeros, width, rows, group):
        value = g.op(
            "com.microsoft::MatMulNBits",
            x,
            codes,
            scales,
            zeros,
            K_i=width,
            N_i=rows,
            bits_i=4,
            block_size_i=group,
        )
        sizes = x.type().varyingSizes()
        if sizes:
            value.setType(x.type().with_sizes([*sizes[:-1], rows]))
        return value


class Linear(nn.Module):
    def __init__(self, codes, scales, zeros, group, pack):
        super().__init__()
        self.rows, self.width = codes.shape
        self.group = group
        blocks = self.width // group
        self.register_buffer(
            "codes",
            torch.from_numpy(pack(codes).reshape(self.rows, blocks, group // 2)),
        )
        self.register_buffer("scales", scales.float().reshape(self.rows, blocks))
        zeros = np.pad(zeros, ((0, 0), (0, blocks % 2)))
        self.register_buffer(
            "zeros", torch.from_numpy(zeros[:, ::2] | (zeros[:, 1::2] << 4))
        )

    def forward(self, x):
        return NBits.apply(
            x, self.codes, self.scales, self.zeros, self.width, self.rows, self.group
        )


class Text(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        self.gain = lm.config.hidden_size**0.5
        self.window = lm.config.sliding_window

    def forward(self, inputs_embeds, attention_mask):
        pos = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        valid = attention_mask[:, None, None, :].bool()
        nearby = (pos[:, None] - pos[None, :]).abs() <= self.window
        floor = torch.finfo(inputs_embeds.dtype).min
        masks = {
            "full_attention": (~valid).to(inputs_embeds.dtype) * floor,
            "sliding_attention": (~(valid & nearby)).to(inputs_embeds.dtype) * floor,
        }
        hidden = self.lm(
            inputs_embeds=inputs_embeds * self.gain,
            attention_mask=masks,
            position_ids=pos.unsqueeze(0),
        ).last_hidden_state
        weight = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return F.normalize((hidden * weight).sum(1) / weight.sum(1), dim=-1)


class Vision(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vision = model.vision_tower
        self.projector = model.embed_vision
        self.gain = model.config.text_config.hidden_size**0.5
        y, x = torch.meshgrid(torch.arange(42), torch.arange(60), indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), dim=-1).reshape(1, 2520, 2))

    def forward(self, pixel_values):
        # Every image fills the same patch grid after letterboxing. Position tables
        # and pooling weights broadcast across B; all 2520 patches are valid.
        padding = (self.grid == -1).all(dim=-1)
        hidden = self.vision.patch_embedder(pixel_values, self.grid, padding)
        encoder = self.vision.encoder
        rotary = encoder.rotary_emb(hidden, self.grid)
        for layer in encoder.layers:
            hidden = layer(
                hidden,
                attention_mask=None,
                position_embeddings=rotary,
                position_ids=self.grid,
            )
        pooled, _ = self.vision.pooler(hidden, self.grid, padding, 280)
        return self.projector(pooled) / self.gain


def load_model(source):
    sys.path.insert(0, str(source.resolve()))
    from worldseek_mini_codec import decode_entry, nibbles

    meta = json.loads((source / "lowbit.json").read_text())
    path = source / "model.safetensors"
    with path.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != meta["model_safetensors_sha256"]
        ):
            raise ValueError("SafeTensors checksum mismatch")
    stored = load_file(str(path))
    with init_empty_weights(include_buffers=False):
        config = AutoConfig.from_pretrained(source, local_files_only=True)
        model = AutoModel.from_config(
            config, dtype=torch.float32, attn_implementation="eager"
        )
    model.language_model.embed_tokens = nn.Identity()
    dense = {
        k[6:]: v.float()
        for k, v in stored.items()
        if k.startswith("dense.")
        and not k.startswith("dense.language_model.embed_tokens.")
    }
    positions = {}
    for name, entry in meta["entries"].items():
        if entry["kind"] == "embedding":
            continue
        codes, scales, zeros = decode_entry(entry, stored)
        group = entry["group"]
        if entry["kind"] == "linear":
            model.set_submodule(name, Linear(codes, scales, zeros, group, nibbles))
        elif entry["kind"] == "position":
            values = (
                codes.reshape(*zeros.shape, group).astype(np.float32)
                - zeros[:, :, None]
            )
            table = torch.from_numpy(values * scales.numpy()[:, :, None]).reshape(
                codes.shape
            )
            positions[int(name.rsplit(".", 1)[1])] = table.bfloat16().float()
        else:
            raise ValueError(entry["kind"])
    dense["vision_tower.patch_embedder.position_embedding_table"] = torch.stack(
        [positions[k] for k in sorted(positions)]
    )
    info = model.load_state_dict(dense, strict=False, assign=True)
    if info.unexpected_keys or any(t.is_meta for t in model.parameters()):
        raise ValueError(f"Incomplete dense weights: {info}")
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent.parent
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--onnx-dir", type=Path, default=here / "rebuilt")
    args = parser.parse_args()
    target = args.onnx_dir.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        parser.error(f"Choose a new output directory for the export: {target}")
    torch.set_num_threads(4)
    model = load_model(args.source)
    text_args = (torch.zeros(1, 12, 512), torch.ones(1, 12, dtype=torch.long))
    with (
        tempfile.TemporaryDirectory(dir=target.parent) as scratch,
        torch.inference_mode(),
    ):
        ready = Path(scratch) / "model"
        ready.mkdir()
        for net, inputs, names, output, filename in [
            (
                Text(model.language_model),
                text_args,
                ["inputs_embeds", "attention_mask"],
                "embedding",
                "desktop-text-native34.onnx",
            ),
            (
                Vision(model),
                (torch.zeros(1, 2520, 768),),
                ["pixel_values"],
                "visual_slots",
                "desktop-vision-native34-960x672.onnx",
            ),
        ]:
            text = output == "embedding"
            raw = Path(scratch) / "raw.onnx"
            torch.onnx.export(
                net.eval(),
                inputs,
                str(raw),
                input_names=names,
                output_names=[output],
                dynamic_axes={
                    **{n: ({0: "B", 1: "S"} if text else {0: "B"}) for n in names},
                    output: {0: "B"},
                },
                opset_version=18,
                custom_opsets={"com.microsoft": 1},
                dynamo=False,
            )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            opts.optimized_model_filepath = str(Path(scratch) / "optimized.onnx")
            ort.InferenceSession(str(raw), opts, providers=["CPUExecutionProvider"])
            graph = onnx.load(opts.optimized_model_filepath)
            for axis, size in enumerate([768] if text else [280, 512], 1):
                graph.graph.output[0].type.tensor_type.shape.dim[axis].dim_value = size
            ops = [node.op_type for node in graph.graph.node]
            if ops.count("MatMulNBits") != (217 if text else 112) or {
                "QuantizeLinear",
                "DequantizeLinear",
            }.intersection(ops):
                raise ValueError(
                    "Unexpected packed operators or activation quantization"
                )
            save_graph(graph, ready, filename)
        save_assets(args.source, ready)
        ready.rename(target)


if __name__ == "__main__":
    main()
