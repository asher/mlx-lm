# Copyright © 2025 Apple Inc.

from pathlib import Path
from typing import Dict, List, Optional


def load_imatrix(path: str) -> Dict[str, "numpy.ndarray"]:
    """Load an imatrix file (legacy ``.dat`` or GGUF) into ``{name: ndarray}``.

    Args:
        path: Path to the imatrix file.

    Returns:
        dict: Maps tensor name to float32 importance vector.
    """
    p = Path(path)
    if ".gguf" in p.name:
        return _load_imatrix_gguf(p)
    return _load_imatrix_dat(p)


def _load_imatrix_dat(path: Path) -> Dict[str, "numpy.ndarray"]:
    import numpy as np

    out: Dict[str, "numpy.ndarray"] = {}
    with path.open("rb") as f:
        data = f.read()
    pos = 0
    (n_entries,) = np.frombuffer(data, dtype=np.int32, count=1, offset=pos)
    pos += 4
    for _ in range(int(n_entries)):
        (name_len,) = np.frombuffer(data, dtype=np.int32, count=1, offset=pos)
        pos += 4
        name = data[pos : pos + int(name_len)].decode("utf-8")
        pos += int(name_len)
        _ncall, nval = np.frombuffer(data, dtype=np.int32, count=2, offset=pos)
        pos += 8
        nval = int(nval)
        vals = np.frombuffer(data, dtype=np.float32, count=nval, offset=pos).copy()
        pos += nval * 4
        out[name] = vals
    return out


def _load_imatrix_gguf(path: Path) -> Dict[str, "numpy.ndarray"]:
    import numpy as np

    try:
        import gguf  # type: ignore[import-not-found]
    except ImportError:
        raise ImportError(
            "GGUF imatrix support requires the 'gguf' package: pip install gguf"
        )
    reader = gguf.GGUFReader(path, "r")
    raw: Dict[str, "numpy.ndarray"] = {}
    for tensor in reader.tensors:
        raw[tensor.name] = np.asarray(tensor.data, dtype=np.float32).copy()

    # GGUF imatrix stores .counts (scalar) and .in_sum2 (importance vector)
    # pairs per tensor. Normalize: importance = in_sum2 / counts.
    sum2_keys = [k for k in raw if k.endswith(".in_sum2")]
    if sum2_keys:
        out: Dict[str, "numpy.ndarray"] = {}
        for s2_key in sum2_keys:
            base = s2_key.removesuffix(".in_sum2")
            counts_key = base + ".counts"
            counts = float(raw[counts_key].item()) if counts_key in raw else 1.0
            if counts > 0:
                out[base] = raw[s2_key] / counts
        return out

    return raw


def map_imatrix_to_hf(
    imatrix: Dict[str, "numpy.ndarray"],
    hf_paths: List[str],
    arch_string: Optional[str] = None,
) -> Dict[str, "numpy.ndarray"]:
    """Resolve imatrix tensor names against HF module paths.

    Tries identity match first (HF-format keys with ``.weight`` suffix).
    Falls back to GGUF→HF remap via ``gguf_name_remap`` if available.

    Args:
        imatrix: Raw imatrix data from ``load_imatrix``.
        hf_paths: Module paths that will be quantized.
        arch_string: Model architecture string for GGUF name remapping.

    Returns:
        dict: Maps HF module path to float32 importance vector.
    """
    hf_set = set(hf_paths)
    identity = {
        k.removesuffix(".weight"): v
        for k, v in imatrix.items()
        if k.removesuffix(".weight") in hf_set
    }
    if identity:
        return identity
    if arch_string is None:
        return {}
    try:
        from gguf_name_remap import RemapDecision, parse_gguf_name  # type: ignore
    except ImportError:
        return {}
    out: Dict[str, "numpy.ndarray"] = {}
    for gguf_name, vec in imatrix.items():
        decision = parse_gguf_name(arch_string, gguf_name)
        if decision.kind != RemapDecision.KIND_MAP or decision.hf_name is None:
            continue
        hf_path = decision.hf_name.removesuffix(".weight")
        if hf_path in hf_set:
            out[hf_path] = vec
    return out
