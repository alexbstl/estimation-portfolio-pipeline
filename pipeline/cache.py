"""On-disk cache for expensive per-window and per-date fits.

``DiskCache`` behaves like a dict — ``key in cache``, ``cache[key]``,
``cache[key] = value`` — but stores one file per entry under a directory, so the
cache survives the process and is shared by every worker of a parallel run.

Three details make that safe:

* each value is written to a temporary file in the same directory and then
  moved into place with ``os.replace``, which is atomic, so a reader never sees
  a half-written file;
* the file name is the sha1 of a canonical string built from the key. Keys must
  therefore be *stable across processes*: strings, numbers, timestamps — never
  ``hash()`` of a str or tuple, which Python randomises per interpreter;
* a tuple key's first part names a *subdirectory*, so one cache root holds each
  kind of entry in a folder of its own — ``cache/garch`` for the idiosyncratic
  GARCH fits, ``cache/factor_garch`` for the factor ones, ``cache/characteristic``
  for the characteristic panels. One kind can then be dropped (``rm -rf``) without
  touching the others, and a directory listing says how much of what is cached.
  That first part must therefore be a plain name, not a path.

A fourth detail is ``array_digest``, below: every fit's key carries a digest of
the *numbers* it was computed from, not only of the window dates and the names.
Without it a data refresh is invisible to the cache.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np


def key_string(key) -> str:
    """Canonical string form of a cache key (tuples join their parts with '|')."""
    if isinstance(key, (tuple, list)):
        return "|".join(str(part) for part in key)
    return str(key)


def array_digest(*arrays) -> str:
    """Short, process-stable digest of the float content of one or more arrays.

    **Why every fit key needs one.** A window is identified in a cache key by
    its dates and its universe — but those name the *rows and columns* of the
    return panel, not its values. When the data layer re-downloads a price
    series (a vendor re-adjustment, a corrected bar), the returns inside an
    otherwise identical window change, and every cached fit made from the old
    numbers is stale while its key is unchanged. It would be served silently,
    which is the worst failure a cache has: no error, a wrong answer. Folding
    this digest into the key makes a data refresh invalidate exactly the
    entries the refresh touched, and nothing else — the panels and fits whose
    slice did not move keep their keys and are reused.

    **The cost** is one sha1 over the bytes of the slice the fit actually
    consumes: a few hundred kilobytes for a characteristic panel's window,
    about 2 MB for a GARCH refit's daily block, both under a couple of
    milliseconds against fits measured in seconds. Which is why the digest
    covers the *slice* rather than the whole parquet — hashing the file would
    invalidate every entry whenever any column moved.

    ``arrays`` may be numpy arrays, DataFrames or Series, in any mix; each is
    read as float64 and its shape hashed alongside its bytes, so a reshape is a
    different digest. Nothing here may use ``hash()``, which Python randomises
    per interpreter — the whole point is that a worker process and the next
    run agree.

    Two caveats, both harmless. NaN has more than one bit pattern, and ``-0.0``
    and ``0.0`` have different bytes; either would re-key data that compares
    equal. That is a needless recompute, never a stale hit, and in practice
    pandas produces the one canonical NaN.
    """
    digest = hashlib.sha1()
    for array in arrays:
        values = (array.to_numpy(dtype=np.float64) if hasattr(array, "to_numpy")
                  else np.asarray(array, dtype=np.float64))
        values = np.ascontiguousarray(values)
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(values.tobytes())
    return digest.hexdigest()[:16]


class DiskCache:
    """A dict-like cache of joblib-pickled values, one file per entry."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, key) -> Path:
        """``<directory>/<kind>/<sha1 of the whole key>.pkl``.

        ``kind`` is the first part of a tuple key (a plain key has no
        subdirectory). The digest covers the entire key, that first part
        included, so two kinds can never collide even if the names clash.
        """
        digest = hashlib.sha1(key_string(key).encode("utf-8")).hexdigest()
        kind = str(key[0]) if isinstance(key, (tuple, list)) and len(key) else ""
        return self.directory / kind / f"{digest}.pkl"

    def __contains__(self, key) -> bool:
        return self.path_for(key).exists()

    def __getitem__(self, key):
        path = self.path_for(key)
        if not path.exists():
            raise KeyError(key)
        return joblib.load(path)

    def __setitem__(self, key, value) -> None:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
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
        return len(list(self.directory.rglob("*.pkl")))

    def __repr__(self) -> str:
        return f"DiskCache({self.directory}, {len(self)} entries)"
