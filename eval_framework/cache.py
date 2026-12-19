"""Content-addressed disk caching for renders, masks, and deep feature embeddings."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Optional
from zipfile import BadZipFile

import numpy as np


def fingerprint_array_dict(arrays: Dict[str, np.ndarray]) -> str:
    """Compute a deterministic SHA256 digest of numpy arrays (cameras, images, etc.)."""
    h = hashlib.sha256()
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        h.update(key.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:20]


def fingerprint_payload(payload: Dict[str, Any]) -> str:
    """Compute a deterministic SHA256 digest of JSON-serializable metadata."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


class CacheManager:
    """Manages `.npz` array caches under a configured cache directory."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        self.root = Path(cache_dir)
        self.enabled = enabled
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)
        self.stats = {"hits": 0, "misses": 0}

    def _path(self, namespace: str, key: str) -> Path:
        return self.root / namespace / f"{key}.npz"

    def load_npz(self, namespace: str, key: str) -> Optional[Dict[str, np.ndarray]]:
        if not self.enabled:
            self.stats["misses"] += 1
            return None
        path = self._path(namespace, key)
        if not path.is_file():
            self.stats["misses"] += 1
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
        except (OSError, ValueError, BadZipFile):
            self.stats["misses"] += 1
            return None
        self.stats["hits"] += 1
        return arrays

    def save_npz(self, namespace: str, key: str, arrays: Dict[str, np.ndarray]) -> None:
        if not self.enabled:
            return
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.savez_compressed(stream, **arrays)
                stream.close()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
