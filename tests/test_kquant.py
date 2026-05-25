# Copyright © 2025 Apple Inc.

import struct
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.kquant_layers import (
    CODEC_GEOMETRY,
    ENCODER_CODECS,
    KQUANT_PRESETS,
    KQuantEmbedding,
    KQuantSwitchLinear,
    TensorRole,
    _use_more_bits,
    classify_path,
    classify_tensors,
    extract_layer_idx,
    install_kquant_modules,
    kquant_predicate_builder,
    make_kquant_linear,
    resolve_codec_map,
)
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear


def _make_llama(
    hidden_size=256,
    num_hidden_layers=4,
    intermediate_size=512,
    num_attention_heads=4,
    vocab_size=512,
    tie_word_embeddings=True,
):
    from mlx_lm.models import llama

    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        intermediate_size=intermediate_size,
        num_attention_heads=num_attention_heads,
        rms_norm_eps=1e-5,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_word_embeddings,
    )
    return llama.Model(args)


class TestCodecGeometry(unittest.TestCase):
    def test_all_codecs_present(self):
        expected = {
            "q8_0",
            "q4_0",
            "q4_1",
            "q5_0",
            "q5_1",
            "q4_k",
            "q5_k",
            "q6_k",
            "q3_k",
            "q2_k",
        }
        self.assertEqual(set(CODEC_GEOMETRY.keys()), expected)

    def test_tuple_structure(self):
        for codec, (gs, bits, bpb, wpb) in CODEC_GEOMETRY.items():
            self.assertIsInstance(gs, int, f"{codec} group_size")
            self.assertIsInstance(bits, int, f"{codec} bits")
            self.assertIsInstance(bpb, int, f"{codec} bytes_per_block")
            self.assertIsInstance(wpb, int, f"{codec} weights_per_block")
            self.assertGreater(gs, 0)
            self.assertGreater(bits, 0)
            self.assertGreater(bpb, 0)
            self.assertEqual(
                wpb, gs, f"{codec}: weights_per_block should equal group_size"
            )

    def test_encoder_codecs_subset(self):
        self.assertTrue(ENCODER_CODECS.issubset(set(CODEC_GEOMETRY.keys())))


class TestKQuantModules(unittest.TestCase):
    def test_make_kquant_linear(self):
        codec = "q4_k"
        gs, bits, bpb, wpb = CODEC_GEOMETRY[codec]
        in_dims, out_dims = 256, 128
        layer = make_kquant_linear(in_dims, out_dims, bias=False, codec=codec)

        self.assertIsInstance(layer, nn.QuantizedLinear)
        self.assertEqual(layer.group_size, gs)
        self.assertEqual(layer.bits, bits)
        self.assertEqual(layer.mode, "kquant")
        self.assertEqual(layer.kquant_type, codec)
        self.assertEqual(layer.weight.shape[0], out_dims)
        expected_bytes = (in_dims // wpb) * bpb
        self.assertEqual(layer.weight.shape[1], expected_bytes)
        self.assertEqual(layer.weight.dtype, mx.uint8)
        self.assertEqual(layer.scales.shape, (1,))
        self.assertIsNone(layer.biases)

    def test_make_kquant_linear_with_bias(self):
        layer = make_kquant_linear(256, 128, bias=True, codec="q4_k")
        self.assertTrue("bias" in layer)
        self.assertEqual(layer.bias.shape, (128,))

    def test_kquant_embedding(self):
        codec = "q4_k"
        gs, bits, bpb, wpb = CODEC_GEOMETRY[codec]
        num_emb, dims = 32, 256
        emb = KQuantEmbedding(num_emb, dims, codec)

        self.assertEqual(emb.group_size, gs)
        self.assertEqual(emb.bits, bits)
        self.assertEqual(emb.mode, "kquant")
        self.assertEqual(emb.kquant_type, codec)
        self.assertEqual(emb.num_embeddings, num_emb)
        self.assertEqual(emb.dims, dims)
        expected_bytes = (dims // wpb) * bpb
        self.assertEqual(emb.weight.shape, (num_emb, expected_bytes))

    def test_kquant_embedding_forward(self):
        emb = KQuantEmbedding(32, 256, "q4_k")
        # Manually populate with encoded data
        w = mx.random.normal((32, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        emb.weight = wq
        result = emb(mx.array([0, 1, 2]))
        mx.eval(result)
        self.assertEqual(result.shape, (3, 256))

    def test_kquant_embedding_as_linear(self):
        emb = KQuantEmbedding(32, 256, "q4_k")
        w = mx.random.normal((32, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        emb.weight = wq
        x = mx.random.normal((1, 256))
        result = emb.as_linear(x)
        mx.eval(result)
        self.assertEqual(result.shape, (1, 32))

    def test_kquant_switch_linear(self):
        codec = "q4_k"
        gs, bits, bpb, wpb = CODEC_GEOMETRY[codec]
        n_exp, out_dims, in_dims = 4, 128, 256
        sl = KQuantSwitchLinear(n_exp, out_dims, in_dims, bias=False, codec=codec)

        self.assertEqual(sl.input_dims, in_dims)
        self.assertEqual(sl.output_dims, out_dims)
        self.assertEqual(sl.num_experts, n_exp)
        self.assertEqual(sl.group_size, gs)
        self.assertEqual(sl.bits, bits)
        self.assertEqual(sl.kquant_type, codec)
        expected_bytes = (in_dims // wpb) * bpb
        self.assertEqual(sl.weight.shape, (n_exp, out_dims, expected_bytes))

    def test_kquant_switch_linear_forward(self):
        codec = "q4_k"
        n_exp, out_dims, in_dims = 4, 128, 256
        sl = KQuantSwitchLinear(n_exp, out_dims, in_dims, bias=False, codec=codec)
        w = mx.random.normal((n_exp, out_dims, in_dims))
        wq, _ = mx.quantize(w, group_size=256, bits=4, mode="kquant", kquant_type=codec)
        sl.weight = wq
        x = mx.random.normal((2, 1, in_dims))
        indices = mx.array([0, 2])
        out = sl(x, indices)
        mx.eval(out)
        self.assertEqual(out.shape[-1], out_dims)
        self.assertFalse(mx.isnan(out).any().item())


class TestInstallKQuantModules(unittest.TestCase):
    def test_replaces_linear(self):
        model = _make_llama(num_hidden_layers=2)
        per_tensor = {}
        for path, m in model.named_modules():
            if isinstance(m, nn.Linear):
                per_tensor[path] = "q4_k"
        n = install_kquant_modules(model, per_tensor)
        self.assertGreater(n, 0)
        for path in per_tensor:
            parts = path.split(".")
            mod = model
            for p in parts:
                if isinstance(mod, list):
                    mod = mod[int(p)]
                else:
                    mod = getattr(mod, p)
            self.assertIsInstance(mod, nn.QuantizedLinear)
            self.assertEqual(mod.kquant_type, "q4_k")

    def test_replaces_embedding(self):
        model = _make_llama(num_hidden_layers=2)
        per_tensor = {"model.embed_tokens": "q4_k"}
        n = install_kquant_modules(model, per_tensor)
        self.assertEqual(n, 1)
        self.assertIsInstance(model.model.embed_tokens, KQuantEmbedding)

    def test_replaces_switch_linear(self):
        parent = nn.Module()
        parent.sl = SwitchLinear(256, 128, 4, bias=False)
        per_tensor = {"sl": "q4_k"}
        n = install_kquant_modules(parent, per_tensor)
        self.assertEqual(n, 1)
        self.assertIsInstance(parent.sl, KQuantSwitchLinear)
        self.assertEqual(parent.sl.input_dims, 256)

    def test_skips_unmapped(self):
        model = _make_llama(num_hidden_layers=2)
        n = install_kquant_modules(model, {})
        self.assertEqual(n, 0)


class TestRoleClassifier(unittest.TestCase):
    def test_classify_path_attn(self):
        self.assertEqual(
            classify_path("model.layers.0.self_attn.q_proj"),
            TensorRole.ATTENTION_QKVO,
        )
        self.assertEqual(
            classify_path("model.layers.5.self_attn.v_proj"),
            TensorRole.ATTENTION_QKVO,
        )

    def test_classify_path_ffn(self):
        self.assertEqual(classify_path("model.layers.0.mlp.gate_proj"), TensorRole.FFN)
        self.assertEqual(classify_path("model.layers.0.mlp.down_proj"), TensorRole.FFN)

    def test_classify_path_lm_head(self):
        self.assertEqual(classify_path("lm_head"), TensorRole.LM_HEAD)

    def test_classify_path_embedding(self):
        self.assertEqual(classify_path("model.embed_tokens"), TensorRole.EMBEDDING)

    def test_classify_path_moe_router(self):
        self.assertEqual(
            classify_path("model.layers.0.mlp.gate"), TensorRole.MOE_ROUTER
        )

    def test_classify_path_routed_expert(self):
        self.assertEqual(
            classify_path("model.layers.0.experts.switch_glu.gate_proj"),
            TensorRole.ROUTED_EXPERT,
        )

    def test_classify_path_shared_expert(self):
        self.assertEqual(
            classify_path("model.layers.0.shared_expert.down_proj"),
            TensorRole.SHARED_EXPERT,
        )

    def test_classify_path_linear_attn(self):
        self.assertEqual(
            classify_path("model.layers.0.linear_attn.out_proj"),
            TensorRole.LINEAR_ATTN,
        )

    def test_classify_path_attention_output(self):
        self.assertEqual(
            classify_path("model.layers.0.attn.out_proj"),
            TensorRole.ATTENTION_OUTPUT,
        )

    def test_classify_path_vlm_tower(self):
        self.assertEqual(
            classify_path("vision_tower.encoder.linear"),
            TensorRole.VLM_TOWER,
        )

    def test_classify_path_unknown(self):
        self.assertIsNone(classify_path("model.layers.0.input_layernorm"))

    def test_extract_layer_idx(self):
        self.assertEqual(extract_layer_idx("model.layers.0.self_attn.q_proj"), 0)
        self.assertEqual(extract_layer_idx("model.layers.31.mlp.down_proj"), 31)
        self.assertIsNone(extract_layer_idx("lm_head"))

    def test_classify_tensors_on_model(self):
        model = _make_llama(num_hidden_layers=2)
        roles = classify_tensors(model)
        self.assertGreater(len(roles), 0)
        attn_paths = [p for p, r in roles.items() if r == TensorRole.ATTENTION_QKVO]
        ffn_paths = [p for p, r in roles.items() if r == TensorRole.FFN]
        self.assertEqual(len(attn_paths), 2 * 4)  # 2 layers x 4 (q,k,v,o)
        self.assertEqual(len(ffn_paths), 2 * 3)  # 2 layers x 3 (gate,up,down)


class TestPresets(unittest.TestCase):
    def test_all_presets_exist(self):
        expected = {
            "q2_k",
            "q3_k_m",
            "q4_k_s",
            "q4_k_m",
            "q4_k_xl",
            "q4_k_moe",
            "q5_k_s",
            "q5_k_m",
            "q5_k_xl",
            "q5_k_moe",
            "q6_k",
            "q6_k_xl",
            "q8",
        }
        self.assertEqual(set(KQUANT_PRESETS.keys()), expected)

    def test_all_presets_have_default(self):
        for name, preset in KQUANT_PRESETS.items():
            self.assertIn("default", preset, f"Preset {name} missing default")

    def test_all_preset_codecs_valid(self):
        for name, preset in KQUANT_PRESETS.items():
            for key, codec in preset.items():
                if codec is not None:
                    self.assertIn(
                        codec,
                        CODEC_GEOMETRY,
                        f"Preset {name} key {key} uses unknown codec {codec}",
                    )

    def test_resolve_codec_map_q4_k_m(self):
        model = _make_llama(num_hidden_layers=8)
        role_map = classify_tensors(model)
        codec_map = resolve_codec_map(role_map, preset="q4_k_m", default_codec=None)

        # v_proj gets bumped to q6_k (from _PATH_BUMPS)
        v_proj_codecs = {
            p: c for p, c in codec_map.items() if p.endswith(".self_attn.v_proj")
        }
        for p, c in v_proj_codecs.items():
            self.assertEqual(c, "q6_k", f"{p} should be q6_k")

        # down_proj gets conditional bump via use_more_bits
        down_proj_codecs = {
            p: c for p, c in codec_map.items() if p.endswith(".mlp.down_proj")
        }
        for p, c in down_proj_codecs.items():
            idx = extract_layer_idx(p)
            if _use_more_bits(idx, 8):
                self.assertEqual(c, "q6_k", f"{p} (layer {idx}) should be q6_k")
            else:
                self.assertEqual(c, "q4_k", f"{p} (layer {idx}) should be q4_k")

    def test_resolve_codec_map_q6_k_uniform(self):
        model = _make_llama(num_hidden_layers=2)
        role_map = classify_tensors(model)
        codec_map = resolve_codec_map(role_map, preset="q6_k", default_codec=None)
        for path, codec in codec_map.items():
            self.assertEqual(codec, "q6_k", f"{path} should be q6_k")

    def test_resolve_codec_map_passthrough(self):
        roles = {"model.layers.0.mlp.gate": TensorRole.MOE_ROUTER}
        codec_map = resolve_codec_map(roles, preset="q4_k_m", default_codec=None)
        self.assertIsNone(codec_map["model.layers.0.mlp.gate"])

    def test_resolve_codec_map_vlm_tower_passthrough(self):
        roles = {"vision_tower.encoder.linear": TensorRole.VLM_TOWER}
        codec_map = resolve_codec_map(roles, preset="q4_k_m", default_codec=None)
        self.assertIsNone(codec_map["vision_tower.encoder.linear"])

    def test_resolve_codec_map_overrides(self):
        model = _make_llama(num_hidden_layers=2)
        role_map = classify_tensors(model)
        target = "model.layers.0.self_attn.q_proj"
        codec_map = resolve_codec_map(
            role_map,
            preset="q4_k_m",
            default_codec=None,
            overrides={target: "q8_0"},
        )
        self.assertEqual(codec_map[target], "q8_0")

    def test_use_more_bits(self):
        n = 32
        self.assertTrue(_use_more_bits(0, n))  # first 1/8
        self.assertTrue(_use_more_bits(3, n))  # first 1/8
        self.assertFalse(_use_more_bits(4, n))  # past first 1/8
        self.assertTrue(_use_more_bits(28, n))  # last 1/8
        self.assertTrue(_use_more_bits(31, n))  # last 1/8
        # Every 3rd in middle
        self.assertTrue(_use_more_bits(6, n))  # (6 - 4) % 3 == 2
        self.assertFalse(_use_more_bits(5, n))  # (5 - 4) % 3 == 1

    def test_kquant_predicate_builder(self):
        model = _make_llama(num_hidden_layers=4)
        pred = kquant_predicate_builder("q4_k_m", model)

        for path, module in model.named_modules():
            if not hasattr(module, "to_quantized"):
                continue
            result = pred(path, module)
            if result is False:
                continue
            self.assertIsInstance(result, dict)
            self.assertIn("mode", result)
            self.assertEqual(result["mode"], "kquant")
            self.assertIn("kquant_type", result)
            self.assertIn(result["kquant_type"], CODEC_GEOMETRY)


class TestQuantizeModel(unittest.TestCase):
    def test_kquant_uniform(self):
        from mlx_lm.utils import quantize_model

        model = _make_llama(num_hidden_layers=2, tie_word_embeddings=False)
        model, config = quantize_model(
            model, {}, group_size=None, bits=None, mode="kquant", kquant_type="q4_k"
        )
        self.assertEqual(config["quantization"]["mode"], "kquant")
        per_tensor = config["quantization"]["per_tensor"]
        self.assertGreater(len(per_tensor), 0)
        for path, codec in per_tensor.items():
            self.assertEqual(codec, "q4_k")

    def test_kquant_recipe(self):
        from mlx_lm.kquant_layers import kquant_predicate_builder
        from mlx_lm.utils import quantize_model

        model = _make_llama(num_hidden_layers=4, tie_word_embeddings=False)
        pred = kquant_predicate_builder("q4_k_m", model)
        model, config = quantize_model(
            model, {}, group_size=None, bits=None, mode="kquant", quant_predicate=pred
        )
        per_tensor = config["quantization"]["per_tensor"]
        codecs = set(per_tensor.values())
        self.assertIn("q4_k", codecs)
        self.assertIn("q6_k", codecs)

    def test_kquant_config_format(self):
        from mlx_lm.utils import quantize_model

        model = _make_llama(num_hidden_layers=2, tie_word_embeddings=False)
        model, config = quantize_model(
            model, {}, group_size=None, bits=None, mode="kquant", kquant_type="q4_k"
        )
        for key in ("quantization", "quantization_config"):
            self.assertIn(key, config)
            self.assertEqual(config[key]["mode"], "kquant")
            self.assertIsInstance(config[key]["per_tensor"], dict)


class TestDequantizeModel(unittest.TestCase):
    def test_dequantize_kquant_linear(self):
        from mlx_lm.utils import dequantize_model, quantize_model

        model = _make_llama(num_hidden_layers=2, tie_word_embeddings=False)
        model, _ = quantize_model(
            model, {}, group_size=None, bits=None, mode="kquant", kquant_type="q4_k"
        )
        n_quant = sum(
            1 for _, m in model.named_modules() if isinstance(m, nn.QuantizedLinear)
        )
        self.assertGreater(n_quant, 0)

        model = dequantize_model(model)
        n_quant_after = sum(
            1 for _, m in model.named_modules() if isinstance(m, nn.QuantizedLinear)
        )
        self.assertEqual(n_quant_after, 0)
        n_linear = sum(1 for _, m in model.named_modules() if isinstance(m, nn.Linear))
        self.assertGreater(n_linear, 0)

    def test_dequantize_kquant_embedding(self):
        from mlx_lm.utils import dequantize_model

        model = _make_llama(num_hidden_layers=2)
        per_tensor = {"model.embed_tokens": "q4_k"}
        install_kquant_modules(model, per_tensor)
        self.assertIsInstance(model.model.embed_tokens, KQuantEmbedding)

        # Populate with real quantized data
        w = mx.random.normal((512, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        model.model.embed_tokens.weight = wq

        model = dequantize_model(model)
        self.assertIsInstance(model.model.embed_tokens, nn.Embedding)

    def test_dequantize_kquant_switch_linear(self):
        from mlx_lm.utils import dequantize_model

        parent = nn.Module()
        sl = KQuantSwitchLinear(4, 128, 256, bias=False, codec="q4_k")
        w = mx.random.normal((4, 128, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        sl.weight = wq
        parent.sl = sl
        parent = dequantize_model(parent)
        self.assertIsInstance(parent.sl, SwitchLinear)
        self.assertEqual(parent.sl.weight.shape, (4, 128, 256))


class TestBPW(unittest.TestCase):
    def test_kquant_bpw(self):
        from mlx_lm.utils import compute_bits_per_weight, quantize_model

        model = _make_llama(num_hidden_layers=2, tie_word_embeddings=False)
        model, _ = quantize_model(
            model, {}, group_size=None, bits=None, mode="kquant", kquant_type="q4_k"
        )
        bpw = compute_bits_per_weight(model)
        # q4_k is ~4.5 bpw (144 bytes / 256 weights * 8 = 4.5)
        self.assertGreater(bpw, 3.0)
        self.assertLess(bpw, 6.0)


class TestIMatrix(unittest.TestCase):
    def _write_dat(self, path, entries):
        """Write a .dat imatrix with {name: ndarray} entries."""
        with open(path, "wb") as f:
            f.write(struct.pack("<i", len(entries)))
            for name, vals in entries.items():
                name_b = name.encode("utf-8")
                f.write(struct.pack("<i", len(name_b)))
                f.write(name_b)
                data = np.asarray(vals, dtype=np.float32)
                f.write(struct.pack("<ii", 100, data.size))
                f.write(data.tobytes())

    def test_load_imatrix_dat(self):
        from mlx_lm.imatrix import load_imatrix

        entries = {
            "model.layers.0.self_attn.q_proj.weight": np.ones(256, dtype=np.float32),
            "model.layers.0.mlp.down_proj.weight": np.full(512, 2.0, dtype=np.float32),
        }
        with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as f:
            tmp = f.name
        self._write_dat(tmp, entries)

        loaded = load_imatrix(tmp)
        self.assertEqual(len(loaded), 2)
        self.assertIn("model.layers.0.self_attn.q_proj.weight", loaded)
        np.testing.assert_array_equal(
            loaded["model.layers.0.self_attn.q_proj.weight"],
            entries["model.layers.0.self_attn.q_proj.weight"],
        )
        Path(tmp).unlink()

    def test_map_imatrix_to_hf_identity(self):
        from mlx_lm.imatrix import map_imatrix_to_hf

        imatrix = {
            "model.layers.0.self_attn.q_proj.weight": np.ones(256),
            "model.layers.0.mlp.down_proj.weight": np.ones(512),
        }
        hf_paths = [
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.mlp.down_proj",
            "model.layers.1.self_attn.q_proj",
        ]
        mapped = map_imatrix_to_hf(imatrix, hf_paths)
        self.assertEqual(len(mapped), 2)
        self.assertIn("model.layers.0.self_attn.q_proj", mapped)
        self.assertIn("model.layers.0.mlp.down_proj", mapped)
        self.assertNotIn("model.layers.1.self_attn.q_proj", mapped)

    def test_gguf_extension_detection(self):
        from mlx_lm.imatrix import load_imatrix

        # .dat file should use dat loader
        entries = {"test.weight": np.ones(32, dtype=np.float32)}
        with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as f:
            tmp = f.name
        self._write_dat(tmp, entries)
        loaded = load_imatrix(tmp)
        self.assertEqual(len(loaded), 1)
        Path(tmp).unlink()


class TestIMatrixEncode(unittest.TestCase):
    def test_kquant_encode_with_imatrix(self):
        from mlx_lm.kquant_layers import (
            kquant_encode_with_imatrix,
            kquant_predicate_builder,
        )

        model = _make_llama(num_hidden_layers=2, tie_word_embeddings=False)
        pred = kquant_predicate_builder("q4_k_m", model)

        # Build per-path imatrix with correct dimensions
        imatrix = {}
        for path, module in model.named_modules():
            if hasattr(module, "to_quantized") and isinstance(module, nn.Linear):
                in_dims = module.weight.shape[-1]
                imatrix[path] = np.random.rand(in_dims).astype(np.float32)

        quantized_config = {"quantization": {}}
        kquant_encode_with_imatrix(model, pred, imatrix, quantized_config)
        self.assertGreater(len(quantized_config["quantization"]), 0)

        for path, cfg in quantized_config["quantization"].items():
            self.assertEqual(cfg["mode"], "kquant")
            self.assertIn(cfg["kquant_type"], CODEC_GEOMETRY)


class TestSwitchLayersKQuant(unittest.TestCase):
    def test_quantized_switch_linear_input_dims_kquant(self):
        ql = QuantizedSwitchLinear(
            256,
            128,
            4,
            bias=False,
            group_size=256,
            bits=4,
            mode="kquant",
            kquant_type="q4_k",
        )
        self.assertEqual(ql.input_dims, 256)
        self.assertEqual(ql.output_dims, 128)
        self.assertEqual(ql.num_experts, 4)

    def test_switch_linear_to_quantized_kquant(self):
        sl = SwitchLinear(256, 128, 4, bias=False)
        ql = sl.to_quantized(group_size=256, bits=4, mode="kquant", kquant_type="q4_k")
        self.assertIsInstance(ql, QuantizedSwitchLinear)
        self.assertEqual(ql.kquant_type, "q4_k")
        self.assertEqual(ql.input_dims, 256)


class TestLoRAKQuant(unittest.TestCase):
    def _make_kquant_linear(self, in_dims=256, out_dims=128, codec="q4_k"):
        w = mx.random.normal((out_dims, in_dims))
        wq, _ = mx.quantize(w, group_size=256, bits=4, mode="kquant", kquant_type=codec)
        layer = make_kquant_linear(in_dims, out_dims, bias=False, codec=codec)
        layer.weight = wq
        return layer

    def test_lora_linear_from_base_dims(self):
        from mlx_lm.tuner.lora import LoRALinear

        layer = self._make_kquant_linear(256, 128)
        lora = LoRALinear.from_base(layer, r=8)
        self.assertEqual(lora.lora_a.shape[0], 256)
        self.assertEqual(lora.lora_b.shape[1], 128)

    def test_lora_linear_fuse_requantize(self):
        from mlx_lm.tuner.lora import LoRALinear

        layer = self._make_kquant_linear(256, 128)
        lora = LoRALinear.from_base(layer, r=8)
        fused = lora.fuse(dequantize=False)
        self.assertIsInstance(fused, nn.QuantizedLinear)
        self.assertEqual(getattr(fused, "kquant_type", ""), "q4_k")
        self.assertEqual(fused.group_size, 256)
        self.assertEqual(fused.bits, 4)

    def test_lora_linear_fuse_dequantize(self):
        from mlx_lm.tuner.lora import LoRALinear

        layer = self._make_kquant_linear(256, 128)
        lora = LoRALinear.from_base(layer, r=8)
        fused = lora.fuse(dequantize=True)
        self.assertIsInstance(fused, nn.Linear)
        self.assertEqual(fused.weight.shape, (128, 256))

    def test_lora_embedding_from_base_dims(self):
        from mlx_lm.tuner.lora import LoRAEmbedding

        emb = KQuantEmbedding(32, 256, "q4_k")
        w = mx.random.normal((32, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        emb.weight = wq

        lora_emb = LoRAEmbedding.from_base(emb, r=8)
        self.assertEqual(lora_emb.lora_b.shape[1], 256)

    def test_lora_embedding_fuse(self):
        from mlx_lm.tuner.lora import LoRAEmbedding

        emb = KQuantEmbedding(32, 256, "q4_k")
        w = mx.random.normal((32, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        emb.weight = wq

        lora_emb = LoRAEmbedding.from_base(emb, r=8)
        fused = lora_emb.fuse(dequantize=False)
        self.assertIsInstance(fused, nn.QuantizedEmbedding)

    def test_lora_switch_linear_fuse_dequantize(self):
        from mlx_lm.tuner.lora import LoRASwitchLinear

        sl = KQuantSwitchLinear(4, 128, 256, bias=False, codec="q4_k")
        w = mx.random.normal((4, 128, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        sl.weight = wq

        lora_sl = LoRASwitchLinear.from_base(sl, r=8)
        fused = lora_sl.fuse(dequantize=True)
        self.assertIsInstance(fused, SwitchLinear)
        self.assertEqual(fused.weight.shape, (4, 128, 256))

    def test_lora_switch_linear_fuse_requantize(self):
        from mlx_lm.tuner.lora import LoRASwitchLinear

        sl = KQuantSwitchLinear(4, 128, 256, bias=False, codec="q4_k")
        w = mx.random.normal((4, 128, 256))
        wq, _ = mx.quantize(
            w, group_size=256, bits=4, mode="kquant", kquant_type="q4_k"
        )
        sl.weight = wq

        lora_sl = LoRASwitchLinear.from_base(sl, r=8)
        fused = lora_sl.fuse(dequantize=False)
        self.assertIsInstance(fused, QuantizedSwitchLinear)
        self.assertEqual(fused.kquant_type, "q4_k")
        self.assertEqual(fused.input_dims, 256)


class TestDoRAKQuant(unittest.TestCase):
    def _make_kquant_linear(self, in_dims=256, out_dims=128, codec="q4_k"):
        w = mx.random.normal((out_dims, in_dims))
        wq, _ = mx.quantize(w, group_size=256, bits=4, mode="kquant", kquant_type=codec)
        layer = make_kquant_linear(in_dims, out_dims, bias=False, codec=codec)
        layer.weight = wq
        return layer

    def test_dora_linear_from_base_dims(self):
        from mlx_lm.tuner.dora import DoRALinear

        layer = self._make_kquant_linear(256, 128)
        dora = DoRALinear.from_base(layer, r=8)
        self.assertEqual(dora.lora_a.shape[0], 256)
        self.assertEqual(dora.lora_b.shape[1], 128)
        self.assertEqual(dora.m.shape, (128,))

    def test_dora_linear_fuse_requantize(self):
        from mlx_lm.tuner.dora import DoRALinear

        layer = self._make_kquant_linear(256, 128)
        dora = DoRALinear.from_base(layer, r=8)
        fused = dora.fuse(dequantize=False)
        self.assertIsInstance(fused, nn.QuantizedLinear)
        self.assertEqual(getattr(fused, "kquant_type", ""), "q4_k")

    def test_dora_linear_fuse_dequantize(self):
        from mlx_lm.tuner.dora import DoRALinear

        layer = self._make_kquant_linear(256, 128)
        dora = DoRALinear.from_base(layer, r=8)
        fused = dora.fuse(dequantize=True)
        self.assertIsInstance(fused, nn.Linear)
        self.assertEqual(fused.weight.shape, (128, 256))

    def test_dora_dequantized_weight(self):
        from mlx_lm.tuner.dora import DoRALinear

        layer = self._make_kquant_linear(256, 128)
        dora = DoRALinear.from_base(layer, r=8)
        w = dora._dequantized_weight()
        mx.eval(w)
        self.assertEqual(w.shape, (128, 256))
        self.assertFalse(mx.isnan(w).any().item())


class TestCalibrateIMatrix(unittest.TestCase):
    def test_accum_linear(self):
        from mlx_lm.calibrate_imatrix import _AccumLinear

        base = nn.Linear(256, 128)
        sink = {}
        hook = _AccumLinear(base, "test.weight", sink)

        x = mx.random.normal((2, 10, 256))
        out = hook(x)
        mx.eval(out)
        self.assertEqual(out.shape, (2, 10, 128))
        self.assertIn("test.weight", sink)
        self.assertEqual(sink["test.weight"]["ncall"], 20)  # 2*10 tokens
        mx.eval(sink["test.weight"]["sum_x2"])
        self.assertEqual(sink["test.weight"]["sum_x2"].shape, (256,))

    def test_install_hooks(self):
        from mlx_lm.calibrate_imatrix import _install_hooks

        model = _make_llama(num_hidden_layers=2)
        sink = {}
        n = _install_hooks(model, sink)
        self.assertGreater(n, 0)

        # Forward pass should populate sink
        tokens = mx.array([[1, 2, 3, 4]])
        out = model(tokens)
        mx.eval(out)
        self.assertGreater(len(sink), 0)
        for key, entry in sink.items():
            self.assertIn("sum_x2", entry)
            self.assertIn("ncall", entry)
            self.assertGreater(entry["ncall"], 0)

    def test_write_dat_round_trip(self):
        from mlx_lm.calibrate_imatrix import _write_dat
        from mlx_lm.imatrix import load_imatrix

        sink = {
            "layer.0.weight": {
                "sum_x2": mx.array([10.0, 20.0, 30.0, 40.0]),
                "ncall": 10,
            },
            "layer.1.weight": {
                "sum_x2": mx.array([5.0, 15.0]),
                "ncall": 5,
            },
        }
        with tempfile.NamedTemporaryFile(suffix=".dat", delete=False) as f:
            tmp = f.name
        n = _write_dat(Path(tmp), sink)
        self.assertEqual(n, 2)

        loaded = load_imatrix(tmp)
        self.assertEqual(len(loaded), 2)
        # Values should be sum_x2 / ncall
        np.testing.assert_allclose(
            loaded["layer.0.weight"], [1.0, 2.0, 3.0, 4.0], rtol=1e-5
        )
        np.testing.assert_allclose(loaded["layer.1.weight"], [1.0, 3.0], rtol=1e-5)
        Path(tmp).unlink()

    def test_chunk_corpus(self):
        from mlx_lm.calibrate_imatrix import _chunk_corpus

        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(range(100))

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("test " * 100)
            tmp = f.name

        chunks = _chunk_corpus(FakeTokenizer(), Path(tmp), ctx=32, max_chunks=2)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 32)
        Path(tmp).unlink()


if __name__ == "__main__":
    unittest.main()
