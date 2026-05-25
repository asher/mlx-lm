# Copyright © 2025 Apple Inc.

import re
from enum import Enum
from typing import Callable, Dict, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

# (group_size, bits, bytes_per_block, weights_per_block)
CODEC_GEOMETRY: Dict[str, Tuple[int, int, int, int]] = {
    "q8_0": (32, 8, 34, 32),
    "q4_0": (32, 4, 18, 32),
    "q4_1": (32, 4, 20, 32),
    "q5_0": (32, 5, 22, 32),
    "q5_1": (32, 5, 24, 32),
    "q4_k": (256, 4, 144, 256),
    "q5_k": (256, 5, 176, 256),
    "q6_k": (256, 6, 210, 256),
    "q3_k": (256, 3, 110, 256),
    "q2_k": (256, 2, 84, 256),
}

ENCODER_CODECS = {"q8_0", "q4_k", "q5_k", "q6_k", "q3_k", "q2_k"}


# ---------------------------------------------------------------------------
# Decode-path module classes
# ---------------------------------------------------------------------------


class KQuantEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, dims: int, codec: str):
        super().__init__()
        gs, bits, bpb, wpb = CODEC_GEOMETRY[codec]
        self.group_size = gs
        self.bits = bits
        self.mode = "kquant"
        self.kquant_type = codec
        self.num_embeddings = num_embeddings
        self.dims = dims
        bytes_per_row = (dims // wpb) * bpb
        self.weight = mx.zeros((num_embeddings, bytes_per_row), dtype=mx.uint8)
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        self.freeze()

    def __call__(self, x):
        gathered = self["weight"][x]
        flat = gathered.reshape(-1, gathered.shape[-1])
        deq = mx.dequantize(
            flat,
            self["scales"],
            group_size=self.group_size,
            bits=self.bits,
            mode="kquant",
            kquant_type=self.kquant_type,
        )
        return deq.reshape(*gathered.shape[:-1], self.dims)

    def as_linear(self, x):
        return mx.quantized_matmul(
            x,
            self["weight"],
            scales=self["scales"],
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="kquant",
            kquant_type=self.kquant_type,
        )


def make_kquant_linear(
    in_dims: int, out_dims: int, bias: bool, codec: str
) -> nn.QuantizedLinear:
    gs, bits, bpb, wpb = CODEC_GEOMETRY[codec]
    layer = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(layer)
    layer.group_size = gs
    layer.bits = bits
    layer.mode = "kquant"
    layer.kquant_type = codec
    bytes_per_row = (in_dims // wpb) * bpb
    layer.weight = mx.zeros((out_dims, bytes_per_row), dtype=mx.uint8)
    layer.scales = mx.zeros((1,), dtype=mx.uint8)
    layer.biases = None
    if bias:
        layer.bias = mx.zeros((out_dims,))
    layer.freeze()
    return layer


class KQuantSwitchLinear(nn.Module):
    def __init__(
        self,
        num_experts: int,
        output_dims: int,
        input_dims: int,
        bias: bool,
        codec: str,
    ):
        super().__init__()
        gs, bits, bpb, wpb = CODEC_GEOMETRY[codec]
        self.group_size = gs
        self.bits = bits
        self.mode = "kquant"
        self.kquant_type = codec
        self._input_dims = input_dims
        self._output_dims = output_dims
        self._num_experts = num_experts
        bytes_per_row = (input_dims // wpb) * bpb
        self.weight = mx.zeros(
            (num_experts, output_dims, bytes_per_row), dtype=mx.uint8
        )
        self.scales = mx.zeros((1,), dtype=mx.uint8)
        self.biases = None
        if bias:
            self.bias = mx.zeros((num_experts, output_dims))
        self.freeze()

    @property
    def input_dims(self):
        return self._input_dims

    @property
    def output_dims(self):
        return self._output_dims

    @property
    def num_experts(self):
        return self._num_experts

    def __call__(self, x, indices, sorted_indices=False):
        x = mx.gather_qmm(
            x,
            self["weight"],
            self["scales"],
            self.get("biases"),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            kquant_type=self.kquant_type,
            sorted_indices=sorted_indices,
        )
        if "bias" in self:
            x = x + mx.expand_dims(self["bias"][indices], -2)
        return x


def install_kquant_modules(
    model: nn.Module,
    per_tensor: Dict[str, str],
) -> int:
    """Replace model modules with kquant-mode equivalents based on per_tensor map.

    Args:
        model: The model whose modules will be replaced.
        per_tensor: Maps module path to codec name (e.g. ``{"model.layers.0.self_attn.q_proj": "q5_k"}``).

    Returns:
        int: Number of modules replaced.
    """
    from .models.switch_layers import SwitchLinear

    n_replaced = 0

    def _replace(path: str, module):
        nonlocal n_replaced
        codec = per_tensor.get(path)
        if codec is None:
            return module
        if isinstance(module, nn.Linear):
            out_dims, in_dims = module.weight.shape
            n_replaced += 1
            return make_kquant_linear(in_dims, out_dims, "bias" in module, codec)
        if isinstance(module, nn.Embedding):
            num_emb, dims = module.weight.shape
            n_replaced += 1
            return KQuantEmbedding(num_emb, dims, codec)
        if isinstance(module, SwitchLinear):
            n_experts, out_dims, in_dims = module.weight.shape
            n_replaced += 1
            return KQuantSwitchLinear(
                n_experts, out_dims, in_dims, "bias" in module, codec
            )
        return module

    leaves = model.leaf_modules()
    leaves = tree_map_with_path(_replace, leaves, is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return n_replaced


# ---------------------------------------------------------------------------
# Role classifier
# ---------------------------------------------------------------------------


class TensorRole(str, Enum):
    LINEAR_ATTN = "linear_attn"
    ATTENTION_OUTPUT = "attention_output"
    ATTENTION_QKVO = "attention_qkvo"
    LM_HEAD = "lm_head"
    EMBEDDING = "embedding"
    EMBEDDING_PER_LAYER = "embedding_per_layer"
    VLM_TOWER = "vlm_tower"
    MOE_ROUTER = "moe_router"
    FFN = "ffn"
    SHARED_EXPERT = "shared_expert"
    ROUTED_EXPERT = "routed_expert"


_LINEAR_ATTN = re.compile(r"\.linear_attn\.[^.]+$")
_ATTN_OUT_PROJ = re.compile(r"(?<!self_)\battn\.out_proj$")
_QKVO = re.compile(r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$")
_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")
_LM_HEAD = re.compile(r"(^|\.)lm_head$")
_EMBED_TOKENS = re.compile(r"\b(embed_tokens|wte|word_embeddings)\b")
_EMBED_PER_LAYER = re.compile(r"\bembed_tokens_per_layer\b")
_VLM_TOWER = re.compile(
    r"(^|\.)("
    r"vision_tower|vision_model|visual"
    r"|audio_tower|audio_model"
    r"|multi_modal_projector|vl_connector"
    r"|merger|connector"
    r"|embed_vision|embed_audio"
    r")\."
)
_MOE_ROUTER = re.compile(r"(\.router\.proj" r"|\.mlp\.gate" r"|\.shared_expert_gate)$")
_FFN = re.compile(r"\.mlp\.(gate|up|down)_proj$")
_SHARED_EXPERT = re.compile(r"\.shared_expert\.(gate|up|down)_proj$")
_ROUTED_EXPERTS = re.compile(
    r"\.experts\.switch_glu\.(gate|up|down)_proj$"
    r"|\.mlp\.switch_mlp\.(gate|up|down)_proj$"
    r"|\.mlp\.experts\.\d+\.(gate|up|down)_proj$"
)


def classify_path(path: str) -> Optional[TensorRole]:
    if _LINEAR_ATTN.search(path):
        return TensorRole.LINEAR_ATTN
    if _ATTN_OUT_PROJ.search(path):
        return TensorRole.ATTENTION_OUTPUT
    if _ROUTED_EXPERTS.search(path):
        return TensorRole.ROUTED_EXPERT
    if _MOE_ROUTER.search(path):
        return TensorRole.MOE_ROUTER
    if _QKVO.search(path):
        return TensorRole.ATTENTION_QKVO
    if _LM_HEAD.search(path):
        return TensorRole.LM_HEAD
    if _EMBED_PER_LAYER.search(path):
        return TensorRole.EMBEDDING_PER_LAYER
    if _EMBED_TOKENS.search(path):
        return TensorRole.EMBEDDING
    if _SHARED_EXPERT.search(path):
        return TensorRole.SHARED_EXPERT
    if _FFN.search(path):
        return TensorRole.FFN
    if _VLM_TOWER.search(path):
        return TensorRole.VLM_TOWER
    return None


def classify_tensors(model: nn.Module) -> Dict[str, TensorRole]:
    result: Dict[str, TensorRole] = {}
    for path, module in model.named_modules():
        if not hasattr(module, "to_quantized"):
            continue
        role = classify_path(path)
        if role is not None:
            result[path] = role
    return result


def extract_layer_idx(path: str) -> Optional[int]:
    m = _LAYER_IDX_RE.search(path)
    if m is None:
        return None
    return int(m.group(1))


# ---------------------------------------------------------------------------
# Preset system
# ---------------------------------------------------------------------------

_BF16_PASSTHROUGH_ROLES = frozenset({TensorRole.MOE_ROUTER, TensorRole.VLM_TOWER})

_ATTN_V_BUMP = {".self_attn.v_proj": "q6_k"}
_MAMBA_OUT_BUMP_Q5K = {".linear_attn.out_proj": "q5_k"}
_MAMBA_OUT_BUMP_Q6K = {".linear_attn.out_proj": "q6_k"}
_MAMBA_LINEAR_ATTN_XL = {
    ".linear_attn.out_proj": "q8_0",
    ".linear_attn.in_proj_qkv": "q6_k",
    ".linear_attn.in_proj_z": "q5_k",
}
_MAMBA_LINEAR_ATTN_Q5_XL = {
    ".linear_attn.out_proj": "q8_0",
    ".linear_attn.in_proj_qkv": "q6_k",
    ".linear_attn.in_proj_z": "q6_k",
}

_PRESETS: Dict[str, Dict[str, Optional[str]]] = {
    "q4_k_s": {
        "default": "q4_k",
        TensorRole.ATTENTION_QKVO.value: "q4_k",
        TensorRole.ATTENTION_OUTPUT.value: "q4_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q4_k",
    },
    "q4_k_m": {
        "default": "q4_k",
        TensorRole.ATTENTION_QKVO.value: "q4_k",
        TensorRole.ATTENTION_OUTPUT.value: "q4_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q4_k",
    },
    "q4_k_xl": {
        "default": "q4_k",
        TensorRole.ATTENTION_QKVO.value: "q4_k",
        TensorRole.ATTENTION_OUTPUT.value: "q4_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q4_k",
    },
    "q4_k_moe": {
        "default": "q4_k",
        TensorRole.ATTENTION_QKVO.value: "q4_k",
        TensorRole.ATTENTION_OUTPUT.value: "q4_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q4_k",
        TensorRole.SHARED_EXPERT.value: "q5_k",
        TensorRole.ROUTED_EXPERT.value: "q4_k",
    },
    "q5_k_s": {
        "default": "q5_k",
        TensorRole.ATTENTION_QKVO.value: "q5_k",
        TensorRole.ATTENTION_OUTPUT.value: "q5_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q5_k",
    },
    "q5_k_m": {
        "default": "q5_k",
        TensorRole.ATTENTION_QKVO.value: "q5_k",
        TensorRole.ATTENTION_OUTPUT.value: "q5_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q5_k",
    },
    "q5_k_xl": {
        "default": "q5_k",
        TensorRole.ATTENTION_QKVO.value: "q5_k",
        TensorRole.ATTENTION_OUTPUT.value: "q5_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q5_k",
    },
    "q5_k_moe": {
        "default": "q5_k",
        TensorRole.ATTENTION_QKVO.value: "q5_k",
        TensorRole.ATTENTION_OUTPUT.value: "q5_k",
        TensorRole.LM_HEAD.value: "q6_k",
        TensorRole.EMBEDDING.value: "q5_k",
        TensorRole.SHARED_EXPERT.value: "q6_k",
        TensorRole.ROUTED_EXPERT.value: "q5_k",
    },
    "q3_k_m": {
        "default": "q3_k",
        TensorRole.ATTENTION_QKVO.value: "q3_k",
        TensorRole.ATTENTION_OUTPUT.value: "q3_k",
        TensorRole.LM_HEAD.value: "q5_k",
        TensorRole.EMBEDDING.value: "q3_k",
    },
    "q6_k": {"default": "q6_k"},
    "q6_k_xl": {
        "default": "q6_k",
        TensorRole.ATTENTION_QKVO.value: "q8_0",
        TensorRole.ATTENTION_OUTPUT.value: "q6_k",
        TensorRole.LM_HEAD.value: "q8_0",
        TensorRole.EMBEDDING.value: "q8_0",
    },
    "q2_k": {
        "default": "q2_k",
        TensorRole.ATTENTION_QKVO.value: "q2_k",
        TensorRole.ATTENTION_OUTPUT.value: "q3_k",
        TensorRole.LM_HEAD.value: "q3_k",
        TensorRole.EMBEDDING.value: "q2_k",
    },
    "q8": {"default": "q8_0", TensorRole.EMBEDDING.value: "q8_0"},
}

KQUANT_PRESETS = _PRESETS

_PATH_BUMPS: Dict[str, Dict[str, Optional[str]]] = {
    "q4_k_s": {**_ATTN_V_BUMP, **_MAMBA_OUT_BUMP_Q5K},
    "q4_k_m": {**_ATTN_V_BUMP, **_MAMBA_OUT_BUMP_Q5K},
    "q4_k_moe": {**_ATTN_V_BUMP, **_MAMBA_OUT_BUMP_Q5K},
    "q4_k_xl": {
        **_ATTN_V_BUMP,
        ".mlp.down_proj": "q6_k",
        **_MAMBA_LINEAR_ATTN_XL,
    },
    "q5_k_s": {**_ATTN_V_BUMP, **_MAMBA_OUT_BUMP_Q6K},
    "q5_k_m": {**_ATTN_V_BUMP, **_MAMBA_OUT_BUMP_Q6K},
    "q5_k_moe": {**_ATTN_V_BUMP, **_MAMBA_OUT_BUMP_Q6K},
    "q5_k_xl": {
        **_ATTN_V_BUMP,
        ".mlp.down_proj": "q6_k",
        **_MAMBA_LINEAR_ATTN_Q5_XL,
    },
    "q3_k_m": {".self_attn.v_proj": "q5_k", ".linear_attn.out_proj": "q5_k"},
    "q2_k": {".self_attn.v_proj": "q3_k", ".linear_attn.out_proj": "q3_k"},
    "q6_k_xl": {
        ".self_attn.o_proj": "q6_k",
        ".linear_attn.out_proj": "q8_0",
        ".linear_attn.in_proj_qkv": "q8_0",
        ".linear_attn.in_proj_z": "q8_0",
    },
}


def _use_more_bits(i_layer: int, n_layers: int) -> bool:
    return (
        i_layer < n_layers // 8
        or i_layer >= 7 * n_layers // 8
        or (i_layer - n_layers // 8) % 3 == 2
    )


_LAYER_POSITION_RULES = {"use_more_bits": _use_more_bits}

_LAYER_POSITION_BUMPS: Dict[str, Dict[str, Tuple[str, str]]] = {
    "q4_k_m": {".mlp.down_proj": ("q6_k", "use_more_bits")},
    "q4_k_moe": {".mlp.down_proj": ("q6_k", "use_more_bits")},
    "q5_k_m": {".mlp.down_proj": ("q6_k", "use_more_bits")},
    "q5_k_moe": {".mlp.down_proj": ("q6_k", "use_more_bits")},
    "q3_k_m": {".mlp.down_proj": ("q5_k", "use_more_bits")},
    "q6_k_xl": {".mlp.down_proj": ("q8_0", "use_more_bits")},
}


def resolve_codec_map(
    role_map: Dict[str, TensorRole],
    *,
    preset: Optional[str],
    default_codec: Optional[str],
    overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Optional[str]]:
    """Resolve {path: codec_or_None} for every classified path.

    Priority (highest to lowest):
      1. ``overrides[path]``
      2. Preset path-suffix bump
      3. Layer-position bump (use_more_bits)
      4. Role-specific preset entry
      5. BF16 passthrough roles
      6. Preset default / ``default_codec``
    """
    overrides = overrides or {}
    if preset is not None:
        if preset not in _PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choices: {sorted(_PRESETS)}")
        preset_map = _PRESETS[preset]
    else:
        preset_map = {}
    base_default = preset_map.get("default", default_codec)
    path_bumps = _PATH_BUMPS.get(preset, {}) if preset is not None else {}
    lpos_bumps = _LAYER_POSITION_BUMPS.get(preset, {}) if preset is not None else {}

    n_layers = 0
    if lpos_bumps:
        for path in role_map:
            idx = extract_layer_idx(path)
            if idx is not None and idx + 1 > n_layers:
                n_layers = idx + 1

    out: Dict[str, Optional[str]] = {}
    for path, role in role_map.items():
        if path in overrides:
            out[path] = overrides[path]
            continue

        matched_bump = False
        for suffix, bumped in path_bumps.items():
            if path.endswith(suffix):
                out[path] = bumped
                matched_bump = True
                break
        if matched_bump:
            continue

        matched_lpos = False
        for suffix, (lpos_codec, rule_name) in lpos_bumps.items():
            if path.endswith(suffix):
                i_layer = extract_layer_idx(path)
                if (
                    i_layer is not None
                    and n_layers > 0
                    and _LAYER_POSITION_RULES[rule_name](i_layer, n_layers)
                ):
                    out[path] = lpos_codec
                    matched_lpos = True
                break
        if matched_lpos:
            continue

        if role.value in preset_map:
            out[path] = preset_map[role.value]
            continue

        if role in _BF16_PASSTHROUGH_ROLES:
            out[path] = None
            continue

        out[path] = base_default
    return out


def kquant_predicate_builder(
    preset: str,
    model: nn.Module,
    default_codec: Optional[str] = None,
) -> Callable[[str, nn.Module], Union[bool, dict]]:
    """Build a quant predicate for a kquant preset.

    Returns:
        A callable ``(path, module) -> dict | False`` suitable for
        ``quantize_model(quant_predicate=...)``.
    """
    role_map = classify_tensors(model)
    codec_map = resolve_codec_map(role_map, preset=preset, default_codec=default_codec)

    def predicate(path: str, module: nn.Module) -> Union[bool, dict]:
        codec = codec_map.get(path)
        if codec is None:
            return False
        gs, bits, _, _ = CODEC_GEOMETRY[codec]
        return {
            "group_size": gs,
            "bits": bits,
            "mode": "kquant",
            "kquant_type": codec,
        }

    return predicate


# ---------------------------------------------------------------------------
# Encode-path helpers (imatrix)
# ---------------------------------------------------------------------------


def kquant_encode_with_imatrix(
    model: nn.Module,
    predicate: Callable,
    imatrix_by_path: Dict[str, "numpy.ndarray"],
    quantized_config: dict,
) -> None:
    """Quantize model in-place using kquant with per-tensor imatrix vectors.

    Bypasses ``nn.quantize`` to pass ``imatrix`` directly to ``mx.quantize``.
    """
    import numpy as np

    from .models.switch_layers import SwitchLinear

    replacements = []
    for path, module in model.named_modules():
        if not hasattr(module, "to_quantized"):
            continue
        result = predicate(path, module)
        if result is False:
            continue
        if isinstance(result, dict):
            codec = result["kquant_type"]
        else:
            continue

        w = module.weight
        is_switch = w.ndim == 3
        if is_switch:
            n_experts, out_dims, in_dims = w.shape
        else:
            out_dims, in_dims = w.shape

        gs, bits, _, _ = CODEC_GEOMETRY[codec]
        if in_dims % gs != 0:
            continue

        imatrix_vec = imatrix_by_path.get(path)
        imatrix_arg = None
        if imatrix_vec is not None:
            if imatrix_vec.shape == (in_dims,):
                imatrix_arg = mx.array(imatrix_vec, dtype=mx.float32)

        wq, _ = mx.quantize(
            w,
            group_size=gs,
            bits=bits,
            mode="kquant",
            kquant_type=codec,
            imatrix=imatrix_arg,
        )
        mx.eval(wq)

        has_bias = "bias" in module
        bias_val = module.bias if has_bias else None

        if is_switch:
            replacement = KQuantSwitchLinear(
                n_experts, out_dims, in_dims, has_bias, codec
            )
            replacement.weight = wq
            if has_bias:
                replacement.bias = bias_val
        elif isinstance(module, nn.Embedding):
            replacement = KQuantEmbedding(out_dims, in_dims, codec)
            replacement.weight = wq
        else:
            replacement = make_kquant_linear(in_dims, out_dims, has_bias, codec)
            replacement.weight = wq
            if has_bias:
                replacement.bias = bias_val

        quantized_config["quantization"][path] = {
            "group_size": gs,
            "bits": bits,
            "mode": "kquant",
            "kquant_type": codec,
        }
        replacements.append((path, replacement))

    if replacements:
        from mlx.utils import tree_unflatten

        model.update_modules(tree_unflatten(replacements))
