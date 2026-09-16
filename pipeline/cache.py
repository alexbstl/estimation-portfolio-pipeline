"""On-disk cache for expensive per-window fits (currently the GARCH fits).

``DiskCache`` behaves like a dict — ``key in cache``, ``cache[key]``,
``cache[key] = value`` — but stores one file per entry under a directory, so the
cache survives the process and is shared by every worker of a parallel run.

Two details make that safe:

* each value is written to a temporary file in the same directory and then
  moved into place with ``os.replace``, which is atomic, so a reader never sees
  a half-written file;
* the file name is the sha1 of a canonical string built from the key. Keys must
  therefore be *stable across processes*: strings, numbers, timestamps — never
  ``hash()`` of a str or tuple, which Python randomises per interpreter.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import joblib


def key_string(key) -> str:
    """Canonical string form of a cache key (tuples join their parts with '|')."""
    if isinstance(key, (tuple, list)):
        return "|".join(str(part) for part in key)
    return str(key)


class DiskCache:
    """A dict-like cache of joblib-pickled values, one file per entry."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, key) -> Path:
        digest = hashlib.sha1(key_string(key).encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.pkl"

    def __contains__(self, key) -> bool:
        return self.path_for(key).exists()

    def __getitem__(self, key):
        path = self.path_for(key)
        if not path.exists():
            raise KeyError(key)
        return joblib.load(path)

    def __setitem__(self, key, value) -> None:
        path = self.path_for(key)
        fd, tmp_path = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        os.close(fd)
        try:
            joblib.dump(value, tmp_path)
            os.replace(tmp_path, path)      # atomic: readers see old or new, never partial
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __len__(self) -> int:
        return len(list(self.directory.glob("*.pkl")))

    def __repr__(self) -> str:
        return f"DiskCache({self.directory}, {len(self)} entries)"
