# Copyright © 2025 Apple Inc.
"""
Generate an importance matrix (``.dat``) for kquant quantization.

Runs the model forward over a plain-text calibration corpus, capturing
per-input-feature ``sum(x²) / n_tokens`` on every ``nn.Linear``. Output
is the legacy llama-imatrix binary ``.dat`` format, consumable by
``mlx_lm.convert --imatrix``.

Example::

    mlx_lm.calibrate_imatrix --model Qwen/Qwen3-4B \\
        --corpus calibration.txt --output imatrix.dat

    mlx_lm.convert --model Qwen/Qwen3-4B -q \\
        --quant-predicate q4_k_m --imatrix imatrix.dat \\
        --mlx-path Qwen3-4B-q4_k_m
"""

import argparse
import struct
import sys
from pathlib import Path
from typing import Dict, List

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map_with_path

from .utils import load

_Sink = Dict[str, Dict[str, object]]


class _AccumLinear(nn.Module):
    """Wraps an ``nn.Linear`` to accumulate ``sum(x²)`` per input feature."""

    def __init__(self, base: nn.Module, key: str, sink: _Sink):
        super().__init__()
        self.base = base
        # Store non-module attrs outside MLX's parameter system
        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_sink", sink)

    def __call__(self, x: mx.array, *args, **kwargs) -> mx.array:
        flat = x.astype(mx.float32).reshape(-1, x.shape[-1])
        sq = (flat * flat).sum(axis=0)
        ntok = flat.shape[0]
        entry = self._sink.get(self._key)
        if entry is None:
            self._sink[self._key] = {"sum_x2": sq, "ncall": int(ntok)}
        else:
            entry["sum_x2"] = entry["sum_x2"] + sq
            entry["ncall"] += int(ntok)
        return self.base(x, *args, **kwargs)


def _install_hooks(model: nn.Module, sink: _Sink) -> int:
    """Wrap every ``nn.Linear`` with 2-D weights in ``_AccumLinear``.

    Returns the number of wrapped modules.
    """
    count = 0

    def _replace(path: str, module):
        nonlocal count
        if not isinstance(module, nn.Linear):
            return module
        w = getattr(module, "weight", None)
        if w is None or w.ndim != 2:
            return module
        count += 1
        return _AccumLinear(module, f"{path}.weight", sink)

    leaves = model.leaf_modules()
    leaves = tree_map_with_path(_replace, leaves, is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return count


def _chunk_corpus(
    tokenizer,
    corpus_path: Path,
    ctx: int,
    max_chunks: int,
) -> List[List[int]]:
    """Tokenize a plain-text file into non-overlapping chunks of *ctx* tokens."""
    text = corpus_path.read_text(encoding="utf-8", errors="replace")
    ids = tokenizer.encode(text, add_special_tokens=False)
    chunks: List[List[int]] = []
    for start in range(0, len(ids), ctx):
        chunk = ids[start : start + ctx]
        if len(chunk) < max(1, ctx // 2):
            break
        chunks.append(chunk)
        if 0 < max_chunks <= len(chunks):
            break
    return chunks


def _write_dat(out_path: Path, sink: _Sink) -> int:
    """Write the legacy llama-imatrix ``.dat`` binary format.

    Returns the number of entries written.
    """
    items = []
    for name, entry in sink.items():
        ncall = int(entry["ncall"])
        if ncall == 0:
            continue
        avg = entry["sum_x2"] / float(ncall)
        mx.eval(avg)
        items.append((name, ncall, np.asarray(avg, dtype=np.float32).copy()))

    with out_path.open("wb") as f:
        f.write(struct.pack("<i", len(items)))
        for name, ncall, data in items:
            name_b = name.encode("utf-8")
            f.write(struct.pack("<i", len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<ii", ncall, data.size))
            f.write(data.tobytes())

    return len(items)


def calibrate_imatrix(
    model_path: str,
    corpus: str,
    output: str,
    ctx: int = 512,
    chunks: int = 50,
    trust_remote_code: bool = False,
):
    """Generate an importance matrix from a calibration corpus.

    Args:
        model_path: HF repo id or local path to a bf16/f16 model.
        corpus: Path to a plain-text calibration file.
        output: Path for the output ``.dat`` file.
        ctx: Tokens per forward pass.
        chunks: Maximum number of chunks to process (0 = all).
        trust_remote_code: Trust remote code when loading tokenizer.
    """
    print(f"[INFO] Loading {model_path}")
    model, tokenizer = load(
        model_path,
        tokenizer_config={"trust_remote_code": trust_remote_code},
    )

    sink: _Sink = {}
    n_hooked = _install_hooks(model, sink)
    print(f"[INFO] Hooked {n_hooked} Linear modules")
    if n_hooked == 0:
        print("[ERROR] No quantizable Linear modules found.", file=sys.stderr)
        return

    corpus_path = Path(corpus)
    token_chunks = _chunk_corpus(tokenizer, corpus_path, ctx, chunks)
    if not token_chunks:
        print("[ERROR] Corpus produced no chunks (too short?).", file=sys.stderr)
        return
    print(f"[INFO] {len(token_chunks)} chunks x {ctx} tokens")

    for i, ids in enumerate(token_chunks):
        x = mx.array(ids, dtype=mx.int32).reshape(1, -1)
        logits = model(x)
        mx.eval(logits)
        mx.eval([v["sum_x2"] for v in sink.values()])
        if (i + 1) % 10 == 0 or i + 1 == len(token_chunks):
            print(f"[INFO] Chunk {i + 1}/{len(token_chunks)}")

    out_path = Path(output)
    n_entries = _write_dat(out_path, sink)
    print(f"[INFO] Wrote {out_path} ({n_entries} entries)")


def configure_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an importance matrix for kquant quantization"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF repo id or local path to a bf16/f16 model.",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Path to a plain-text calibration file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for the .dat importance matrix.",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=512,
        help="Context length (tokens per forward pass). Default: 512.",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=50,
        help="Max calibration chunks to process (0 = all). Default: 50.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Trust remote code when loading tokenizer.",
    )
    return parser


def main():
    parser = configure_parser()
    args = parser.parse_args()
    calibrate_imatrix(
        model_path=args.model,
        corpus=args.corpus,
        output=args.output,
        ctx=args.ctx,
        chunks=args.chunks,
        trust_remote_code=args.trust_remote_code,
    )


if __name__ == "__main__":
    main()
