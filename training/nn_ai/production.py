"""Recover the checked-in TypeScript production weights into NumPy checkpoints.

The browser and training pipeline must use the same tensors.  This module only
reads the exported ``NEURAL_PACKED`` JSON object; it never reads hidden cards or
changes the production model.  Run as a script to create an ignored NumPy
checkpoint that can be inspected or used by the self-play pipeline.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from .model import PolicyNet, dequantize_int8

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "src" / "core" / "neural-weights.ts"


def packed_from_typescript(path: str | os.PathLike[str] = DEFAULT_SOURCE) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(r"export const NEURAL_PACKED:\s*PackedNet\s*=\s*(\{.*\});\s*;?\s*$", text, re.DOTALL)
    if not match:
        raise ValueError(f"NEURAL_PACKED was not found in {path}")
    value = json.loads(match.group(1))
    if not isinstance(value, dict) or "policy" not in value:
        raise ValueError("NEURAL_PACKED has no policy object")
    return value


def _matrix(packed: dict, name: str) -> np.ndarray:
    item = packed[name]
    shape = tuple(int(x) for x in item["shape"])
    if len(shape) != 2 or any(x <= 0 for x in shape):
        raise ValueError(f"invalid shape for {name}: {shape}")
    raw = base64.b64decode(item["data"], validate=True)
    expected = int(np.prod(shape)) * np.dtype(np.int8).itemsize
    if len(raw) != expected:
        raise ValueError(f"{name}: decoded {len(raw)} bytes, expected {expected}")
    scales = np.asarray(item["scales"], dtype=np.float32)
    if scales.shape != (shape[1],) or not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError(f"invalid scales for {name}")
    matrix = dequantize_int8(np.frombuffer(raw, dtype=np.int8).reshape(shape), scales)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"non-finite values in {name}")
    return matrix.astype(np.float32)


def _vector(packed: dict, name: str, length: int) -> np.ndarray:
    value = np.asarray(packed[name], dtype=np.float32)
    if value.shape != (length,) or not np.all(np.isfinite(value)):
        raise ValueError(f"invalid vector {name}: expected {(length,)}")
    return value


def policy_from_packed(packed: dict) -> PolicyNet:
    """Decode and validate one packed policy network without mutating it."""
    if not isinstance(packed, dict):
        raise ValueError("policy must be an object")
    dim, hidden = int(packed["dim"]), int(packed["hidden"])
    if dim <= 0 or hidden <= 0:
        raise ValueError("invalid network dimensions")
    net = PolicyNet(dim=dim, hidden=hidden, seed=0, n_cards=52)
    net.W1 = _matrix(packed, "W1")
    net.W2 = _matrix(packed, "W2")
    net.Wp = _matrix(packed, "Wp")
    net.Wv = _matrix(packed, "Wv")
    expected = {
        "W1": (dim, hidden), "W2": (hidden, hidden),
        "Wp": (hidden, 52), "Wv": (hidden, 2),
        "b1": (hidden,), "b2": (hidden,), "bp": (52,), "bv": (2,),
        "mean": (dim,), "std": (dim,),
    }
    for name, shape in expected.items():
        actual = getattr(net, name).shape
        if actual != shape:
            raise ValueError(f"{name}: shape {actual}, expected {shape}")
    net.b1 = _vector(packed, "b1", hidden)
    net.b2 = _vector(packed, "b2", hidden)
    net.bp = _vector(packed, "bp", 52)
    net.bv = _vector(packed, "bv", 2)
    net.mean = _vector(packed, "mean", dim)
    net.std = _vector(packed, "std", dim)
    if np.any(net.std <= 0):
        raise ValueError("standard deviations must be positive")
    return net


def recover(source: str | os.PathLike[str], output: str | os.PathLike[str], report: str | os.PathLike[str] | None = None) -> dict:
    source = Path(source)
    output = Path(output)
    packed_doc = packed_from_typescript(source)
    net = policy_from_packed(packed_doc["policy"])
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp.npz")
    net.save(tmp)
    os.replace(tmp, output)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata = {
        "source": str(source),
        "sourceSha256": digest,
        "checkpoint": str(output),
        "architecture": {"dim": net.dim, "hidden": net.hidden, "policyCards": net.n_cards},
        "parameters": net.count_params(),
        "trump": packed_doc.get("trump") is not None,
        "note": "Recovered production tensors; this is provenance recovery, not evidence of improved strength.",
    }
    if report:
        report_path = Path(report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(ROOT / "training" / "checkpoints" / "nn_production_recovered.npz"))
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    print(json.dumps(recover(args.source, args.out, args.report or None), indent=2, ensure_ascii=False))
