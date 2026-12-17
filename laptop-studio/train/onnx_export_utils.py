"""Shared helpers for clean Optimum ONNX export + dynamic QUInt8 quantization (including If subgraphs)."""
import hashlib
import os
import sys
import types
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def disable_broken_diffusers_patch():
    import optimum.utils as ou
    import optimum.utils.import_utils as iu

    false_fn = lambda *args, **kwargs: False
    ou.is_diffusers_version = false_fn
    iu.is_diffusers_version = false_fn
    iu._diffusers_available = False
    ou._diffusers_available = False

    fake_diff = types.ModuleType("diffusers")
    fake_diff.DiffusionPipeline = object
    fake_models = types.ModuleType("diffusers.models")
    fake_tf = types.ModuleType("diffusers.models.transformers")
    fake_flux = types.ModuleType("diffusers.models.transformers.transformer_flux")
    fake_flux.apply_rotary_emb = lambda *a, **kw: None
    sys.modules["diffusers"] = fake_diff
    sys.modules["diffusers.models"] = fake_models
    sys.modules["diffusers.models.transformers"] = fake_tf
    sys.modules["diffusers.models.transformers.transformer_flux"] = fake_flux


def _dedup_graph_recursive(graph: onnx.GraphProto, root_hash_to_name: dict, is_root: bool) -> int:
    removed = 0
    dedup_map = {}
    for init in graph.initializer:
        if len(init.raw_data) >= 4096:
            h = hashlib.sha256(init.raw_data).hexdigest() + f"|{init.data_type}|{list(init.dims)}"
            if h in root_hash_to_name:
                dedup_map[init.name] = root_hash_to_name[h]
            elif is_root:
                root_hash_to_name[h] = init.name

    for n in graph.node:
        for idx, inp in enumerate(n.input):
            if inp in dedup_map:
                n.input[idx] = dedup_map[inp]
        for attr in n.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                removed += _dedup_graph_recursive(attr.g, root_hash_to_name, is_root=False)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs:
                    removed += _dedup_graph_recursive(sg, root_hash_to_name, is_root=False)

    if dedup_map:
        kept = [init for init in graph.initializer if init.name not in dedup_map]
        removed += len(dedup_map)
        del graph.initializer[:]
        graph.initializer.extend(kept)
    return removed


def quantize_with_aligned_shared_weights(
    enc_in: str,
    dec_in: str,
    enc_out: str,
    dec_out: str,
):
    """
    Quantize encoder + merged decoder (with EnableSubgraph=True for If branches) to QUInt8,
    and deduplicate identical quantized constants across graph & subgraphs.
    """
    quantize_dynamic(
        model_input=enc_in,
        model_output=enc_out,
        weight_type=QuantType.QUInt8,
        extra_options={"EnableSubgraph": True},
    )
    quantize_dynamic(
        model_input=dec_in,
        model_output=dec_out,
        weight_type=QuantType.QUInt8,
        extra_options={"EnableSubgraph": True},
    )

    model = onnx.load(dec_out, load_external_data=False)
    root_hashes = {}
    removed = _dedup_graph_recursive(model.graph, root_hashes, is_root=True)
    if removed > 0:
        onnx.save(model, dec_out)
        print(f"Deduplicated {removed} shared quantized initializers in {os.path.basename(dec_out)}")
