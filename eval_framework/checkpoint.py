"""Atomic, local checkpoints for interrupted evaluation runs.

Checkpoint payloads are trusted artifacts produced by this run, not input datasets.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from eval_framework.cache import fingerprint_payload


def atomic_write(path, write, mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode=mode, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_partial_csv(path, frames):
    if frames:
        atomic_write(path, lambda stream: pd.concat(frames, ignore_index=True).to_csv(stream, index=False), mode="w")


class Checkpoints:
    def __init__(self, root):
        self.root = Path(root)

    @classmethod
    def for_run(cls, cfg):
        root = Path(cfg.output_dir) / "checkpoints"
        root.mkdir(parents=True, exist_ok=True)
        identity = {"version": 1, "configuration": fingerprint_payload(cfg.to_dict())}
        marker = root / "run.json"
        if marker.exists():
            if json.loads(marker.read_text()) != identity:
                raise ValueError("Checkpoint configuration differs. Use a fresh output directory for a changed experiment.")
        else:
            atomic_write(marker, lambda stream: json.dump(identity, stream), mode="w")
        return cls(root)

    def child(self, name):
        return Checkpoints(self.root / name)

    def _path(self, key):
        return self.root / (fingerprint_payload({"key": key}) + ".pkl")

    def load(self, key):
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            with path.open("rb") as stream:
                return pickle.load(stream)
        except (OSError, EOFError, pickle.UnpicklingError) as exc:
            print(f"Checkpoint {path.name} could not be restored ({type(exc).__name__}); recomputing its work.", flush=True)
            return None

    def save(self, key, value):
        atomic_write(self._path(key), lambda stream: pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL))
