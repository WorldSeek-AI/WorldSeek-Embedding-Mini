"""Independent packed-GPU HF implementation of WorldSeek MINI (M6.6) (parity reference for the vLLM adapter)."""
import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModel

from worldseek_mini_runtime import PackedEmbedding, PackedLinear, dequant, read_pack


def load(folder, device="cuda"):
    config = AutoConfig.from_pretrained(folder, local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    meta, tensors = read_pack(folder)
    dense = {k[6:]: v for k, v in tensors.items() if k.startswith("dense.")}
    position, coverage = {}, []
    for name, entry in meta["entries"].items():
        key = entry["key"]
        packed, scales, zeros = tensors[key + ".packed"], tensors[key + ".scales"], tensors[key + ".zeros"]
        n, k = entry["shape"]
        if entry["kind"] == "linear":
            model.set_submodule(name, PackedLinear(packed, scales, zeros, n, k, entry["group"], device))
        elif entry["kind"] == "embedding":
            ids = dense.pop(name + ".special_ids")
            special = dense.pop(name + ".special_values")
            model.set_submodule(name, PackedEmbedding(packed, scales, zeros, ids, special, entry["group"], device, scale_output=True))
        elif entry["kind"] == "position":
            position[int(name.rsplit(".", 1)[1])] = dequant(packed, scales, zeros, entry["group"]).to(torch.bfloat16)
        else:
            raise ValueError(entry["kind"])
        coverage.append(name)
    dense["vision_tower.patch_embedder.position_embedding_table"] = torch.stack([position[i] for i in sorted(position)])
    result = model.load_state_dict(dense, strict=False, assign=True)
    expected_missing = {name + "." + suffix for name, entry in meta["entries"].items() if entry["kind"] != "position"
                        for suffix in (("packed", "scales", "zeros", "special", "lookup", "weight") if entry["kind"] == "embedding"
                                       else ("packed", "scales", "zeros"))}
    assert set(result.missing_keys) == expected_missing, (sorted(set(result.missing_keys) ^ expected_missing)[:20])
    assert not result.unexpected_keys, result.unexpected_keys
    remaining = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device.type == "meta"]
    assert not remaining, remaining
    model.to(device).eval().requires_grad_(False)
    model.packed_source_receipt = {"packed_modules": len(coverage), "source_sha256": meta["source_checkpoint_sha256"]}
    return model
