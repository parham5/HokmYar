"""Atomic, resumable NumPy training checkpoints.

Policy and trump checkpoints contain the model, Adam moments, NumPy RNG state,
data split/order, epoch and batch position.  Writes use a temporary file in the
same directory followed by an atomic rename, so an interrupted write cannot look
like a valid checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .model import Adam, PolicyNet, TrumpNet

MODEL_KEYS = ("W1", "b1", "W2", "b2", "Wp", "bp", "Wv", "bv", "mean", "std")
TRUMP_MODEL_KEYS = ("W1", "b1", "W2", "b2", "Wo", "bo", "mean", "std")


def _json_default(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def atomic_json(path: str | os.PathLike[str], value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, default=_json_default)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_npz(path: str | os.PathLike[str], arrays: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_model(net: PolicyNet | TrumpNet, path: str | os.PathLike[str]) -> None:
    """Save either model type without exposing a partial checkpoint."""
    if isinstance(net, PolicyNet):
        keys, meta = MODEL_KEYS, {"dim": net.dim, "hidden": net.hidden, "n_cards": net.n_cards}
    else:
        keys, meta = TRUMP_MODEL_KEYS, {"dim": net.dim, "hidden": net.hidden}
    arrays = {key: getattr(net, key) for key in keys}
    arrays["meta"] = np.asarray(json.dumps(meta))
    atomic_npz(path, arrays)


def file_manifest(files: list[str], data_dir: str | os.PathLike[str]) -> list[dict[str, str]]:
    """Identify the exact shards used by a run, independent of checkout path."""
    result = []
    for filename in sorted(files):
        path = Path(filename)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        try:
            name = str(path.relative_to(data_dir))
        except ValueError:
            name = path.name
        result.append({"path": name, "sha256": digest.hexdigest(), "bytes": str(path.stat().st_size)})
    return result


def _save_state(path, *, model_type: str, net: PolicyNet | TrumpNet, optimizer: Adam,
                rng: np.random.Generator, epoch: int, next_batch: int, order: np.ndarray,
                train_idx: np.ndarray, val_idx: np.ndarray, step: int, history: list[dict],
                data_manifest: list[dict], config: dict, epoch_stats: list[dict] | None = None) -> None:
    keys = MODEL_KEYS if model_type == 'policy' else TRUMP_MODEL_KEYS
    arrays: dict[str, np.ndarray] = {key: getattr(net, key) for key in keys}
    for i, (moment, velocity) in enumerate(zip(optimizer.m, optimizer.v)):
        arrays[f"opt_m_{i}"] = moment
        arrays[f"opt_v_{i}"] = velocity
    arrays.update({
        "train_idx": train_idx.astype(np.int64), "val_idx": val_idx.astype(np.int64),
        "order": order.astype(np.int64),
        "state": np.asarray(json.dumps({
            "version": 1, "modelType": model_type, "dim": net.dim, "hidden": net.hidden,
            "n_cards": getattr(net, 'n_cards', 52), "epoch": int(epoch),
            "nextBatch": int(next_batch), "step": int(step),
            "optimizer": {"t": optimizer.t, "lr": optimizer.lr, "b1": optimizer.b1,
                          "b2": optimizer.b2, "eps": optimizer.eps},
            "rng": rng.bit_generator.state, "history": history, "epochStats": epoch_stats or [],
            "dataManifest": data_manifest, "config": config,
        }, default=_json_default)),
    })
    atomic_npz(path, arrays)


def _load_state(path, expected_type: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        state = json.loads(str(z["state"]))
        if int(state.get("version", 0)) != 1:
            raise ValueError("unsupported training checkpoint version")
        model_type = state.get("modelType", 'policy')
        if model_type != expected_type:
            raise ValueError(f"checkpoint is {model_type}, expected {expected_type}")
        if expected_type == 'policy':
            net = PolicyNet(dim=int(state["dim"]), hidden=int(state["hidden"]), seed=0,
                            n_cards=int(state["n_cards"]))
            keys = MODEL_KEYS
        else:
            net = TrumpNet(dim=int(state["dim"]), hidden=int(state["hidden"]), seed=0)
            keys = TRUMP_MODEL_KEYS
        for key in keys:
            value = z[key].astype(np.float32)
            if value.shape != getattr(net, key).shape or not np.all(np.isfinite(value)):
                raise ValueError(f"invalid checkpoint tensor {key}")
            setattr(net, key, value)
        if np.any(net.std <= 0):
            raise ValueError("checkpoint standard deviations must be positive")
        optimizer = Adam(net.params(), lr=float(state["optimizer"]["lr"]), b1=float(state["optimizer"]["b1"]),
                         b2=float(state["optimizer"]["b2"]), eps=float(state["optimizer"]["eps"]))
        for i, (moment, velocity) in enumerate(zip(optimizer.m, optimizer.v)):
            moment[:] = z[f"opt_m_{i}"].astype(np.float32)
            velocity[:] = z[f"opt_v_{i}"].astype(np.float32)
        optimizer.t = int(state["optimizer"]["t"])
        rng = np.random.default_rng(0)
        rng.bit_generator.state = state["rng"]
        return {
            "net": net, "optimizer": optimizer, "rng": rng, "state": state,
            "train_idx": z["train_idx"].astype(np.int64), "val_idx": z["val_idx"].astype(np.int64),
            "order": z["order"].astype(np.int64),
        }


def save_policy_state(path, **kwargs) -> None:
    _save_state(path, model_type='policy', **kwargs)


def load_policy_state(path) -> dict:
    return _load_state(path, 'policy')


def save_trump_state(path, **kwargs) -> None:
    _save_state(path, model_type='trump', **kwargs)


def load_trump_state(path) -> dict:
    return _load_state(path, 'trump')
