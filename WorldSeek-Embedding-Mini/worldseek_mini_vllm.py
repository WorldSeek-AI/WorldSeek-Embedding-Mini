"""Native vLLM model adapter for WorldSeek MINI (M6.6): packed mixed 3/4-bit (format H: per-tensor group 128/256) GEMMs and gathers, unchanged vLLM attention."""
from pathlib import Path

import torch

ARCH = "WorldSeekMiniForEmbedding"


def register():
    from vllm import ModelRegistry
    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "worldseek_mini_vllm:WorldSeekMiniForEmbedding")


def _model_class():
    from vllm.model_executor.models.embedding_gemma2 import (EmbeddingGemma2DummyInputsBuilder, EmbeddingGemma2Model,
                                                              EmbeddingGemma2MultiModalProcessor, EmbeddingGemma2ProcessingInfo)
    from vllm.model_executor.models.interfaces_base import default_pooling_type
    from vllm.multimodal import MULTIMODAL_REGISTRY

    from worldseek_mini_runtime import PackedEmbedding, PackedLinear, dequant, read_pack

    @MULTIMODAL_REGISTRY.register_processor(EmbeddingGemma2MultiModalProcessor, info=EmbeddingGemma2ProcessingInfo,
                                            dummy_inputs=EmbeddingGemma2DummyInputsBuilder)
    @default_pooling_type(seq_pooling_type="MEAN", tok_pooling_type="ALL")
    class WorldSeekMiniForEmbedding(EmbeddingGemma2Model):
        def __init__(self, *, vllm_config, prefix=""):
            assert vllm_config.parallel_config.tensor_parallel_size == 1, "single-GPU replicas only"
            assert vllm_config.quant_config is None, "this checkpoint carries its own trained mixed 3/4-bit codebooks"
            assert vllm_config.model_config.dtype == torch.bfloat16, "EmbeddingGemma 2 supports BF16/FP32 only; this adapter is verified in BF16"
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            folder = Path(vllm_config.model_config.model)
            meta, tensors = read_pack(folder)
            device = next(self.parameters()).device
            dense = {k[6:]: v for k, v in tensors.items() if k.startswith("dense.")}
            groups, positions, coverage = {}, {}, []
            for name, entry in meta["entries"].items():
                key, g = entry["key"], entry["group"]
                p, s, z = tensors[key + ".packed"], tensors[key + ".scales"], tensors[key + ".zeros"]
                if entry["kind"] == "position":
                    positions[int(name.rsplit(".", 1)[1])] = dequant(p, s, z, g).to(torch.bfloat16)
                    coverage.append(name)
                    continue
                if entry["kind"] == "embedding":
                    self.set_submodule(name, PackedEmbedding(p, s, z, dense.pop(name + ".special_ids"), dense.pop(name + ".special_values"),
                                                             g, device, False))
                    coverage.append(name)
                    continue
                target, order = name, 0
                try:
                    self.get_submodule(target)
                except AttributeError:
                    if ".self_attn." in name:
                        source = name.rsplit(".", 1)[1]
                        assert source in ("q_proj", "k_proj", "v_proj"), name
                        target, order = name.rsplit(".", 1)[0] + ".qkv_proj", ("q_proj", "k_proj", "v_proj").index(source)
                    elif name.endswith((".gate_proj", ".up_proj")):
                        target, order = name.rsplit(".", 1)[0] + ".gate_up_proj", 0 if name.endswith(".gate_proj") else 1
                    else:
                        raise
                groups.setdefault(target, []).append((order, p, s, z, name, g))
                coverage.append(name)
            for target, parts in groups.items():
                parts.sort(key=lambda item: item[0])
                old = self.get_submodule(target)
                if target.endswith(".qkv_proj"):
                    assert [x[0] for x in parts] == [0, 1, 2], target
                elif target.endswith(".gate_up_proj"):
                    assert [x[0] for x in parts] == [0, 1], target
                else:
                    assert len(parts) == 1, target
                assert len({x[5] for x in parts}) == 1, ("mixed group sizes in a fused projection", target)
                p, s, z = (torch.cat([part[i] for part in parts], dim=0) for i in (1, 2, 3))
                assert getattr(old, "bias", None) is None, target
                self.set_submodule(target, PackedLinear(p, s, z, p.shape[0], p.shape[1] * 2, parts[0][5], device,
                                                        return_bias=getattr(old, "return_bias", False)))
            dense["vision_tower.patch_embedder.position_embedding_table"] = torch.stack([positions[i] for i in sorted(positions)])
            self._ws_dense, self._ws_coverage, self._ws_metadata = dense, coverage, meta

        def load_weights(self, weights):
            names = {name for name, tensor in weights}
            assert names == set(self._ws_metadata["tensor_keys"]), ("unexpected safetensors keys", sorted(names ^ set(self._ws_metadata["tensor_keys"]))[:20])
            named, buffers, loaded = dict(self.named_parameters()), dict(self.named_buffers()), set()
            for name, tensor in self._ws_dense.items():
                assert name in named or name in buffers, ("unmapped dense tensor", name)
                target = named.get(name, buffers.get(name))
                assert target.shape == tensor.shape, (name, target.shape, tensor.shape)
                with torch.no_grad():
                    target.copy_(tensor.to(device=target.device, dtype=target.dtype))
                loaded.add(name)
            expected = {name for name in named if not name.endswith(".embed_tokens.weight")}
            assert expected <= loaded, ("unloaded model parameters", sorted(expected - loaded))
            self._ws_dense.clear()
            loaded.update(named)
            return loaded

    return WorldSeekMiniForEmbedding


def __getattr__(name):
    if name == "WorldSeekMiniForEmbedding":
        cls = _model_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)
