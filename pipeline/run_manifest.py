"""What a finished backtest was computed from, and whether it can be reused.

A strategy's saved output is only worth reusing if it was produced by the same
strategy spec, the same code and the same input panels as the run being asked
for. The file's age says none of that, so the runner no longer looks at it
(audit A17). Instead each finished strategy writes ``backtest/manifest.json``:

* ``identity`` — the resolved strategy spec (canonical JSON and its sha1), a
  digest of every loaded panel the backtest reads, a sha1 over the pipeline's
  source, the versions of the numerical packages it ran on, and, for the
  record only, the git revision;
* how the run went — command line, start/end, runtime, panel end date, solver
  fallbacks — and the sha1 of every output file it wrote.

A run owns a complete output set. The runner writes a strategy's outputs into
a clean staging directory beside ``backtest/`` (``staging_dir``), writes the
manifest there last, and only then swaps it into place (``publish``). So a
published ``backtest/`` holds exactly the files its manifest lists: an optional
output the new run did not produce (risk diagnostics, the signal files, a
factor forecast) is gone, not left over from the run before. Readers go
through ``manifest_outputs`` and never discover files on disk.
``reuse_decision`` compares the manifest with the identity of the run being
asked for and names what differs.

A manifest *fingerprints* the inputs; it does not snapshot them. It can say
that today's panel is not the one a result was computed from, but it cannot
bring the old panel back.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from .cache import DiskCache, FitIdentity, array_digest
from .estimation.characteristic_panel import PANEL_FIT
from .estimation.idio import GarchIdioVar

MANIFEST_VERSION = 1
MANIFEST_FILE = "manifest.json"
REPO_ROOT = Path(__file__).resolve().parent.parent

# The data-spec fields that shape the panel a backtest sees. Credentials and
# the paper/live switch are left out: they change who is asked, not what comes
# back (and a key must never be written to disk).
DATA_FIELDS = ("source", "path", "start_date", "use_historical_constituents",
               "min_price", "max_weekly_return", "min_day_coverage",
               "price_source", "fred_series", "availability_lag")

# The loaded data the backtest and its estimators read, each digested on its
# own so a mismatch names the panel that moved. Absent entries are recorded
# as None (the fundamentals slice on an installation that never pulled it).
INPUT_KEYS = ("weekly_ret", "daily_ret", "macro", "prices", "universe",
              "constituents", "hist_constituents", "fundamentals",
              "etf_weekly_ret", "etf_daily_ret", "benchmark_weekly_ret")

# The numerical environment: every package whose version can move a number,
# the solvers ``pipeline/portfolio.py`` hands problems to included. A result
# computed under other versions is not reused unless asked
# (``reuse_decision``'s ``across_environments``).
DEPENDENCIES = ("numpy", "pandas", "scipy", "scikit-learn", "cvxpy", "clarabel",
                "scs", "arch")

# Every kind of fit the shared cache persists, each with the code and packages
# it is computed by. ``DiskCache`` refuses a kind that is not here.
FIT_IDENTITIES = (GarchIdioVar.FIT, PANEL_FIT)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def canonical_spec(cov_spec, ret_spec, bt_spec, data_spec) -> dict:
    """The resolved strategy as a plain dict: everything that shapes its numbers.

    The ``evaluation:`` block is not here — it only scores finished returns,
    so changing it must not force a rerun. ``idiosyncratic.n_jobs`` is dropped
    because the runner sets it from ``--jobs``: it changes speed, not results.
    """
    covariance = asdict(cov_spec)
    covariance.get("idiosyncratic", {}).pop("n_jobs", None)
    data = asdict(data_spec)
    return {"covariance": covariance,
            "returns": asdict(ret_spec),
            "backtest": asdict(bt_spec),
            "data": {field: data.get(field) for field in DATA_FIELDS}}


def spec_json(spec: dict) -> str:
    """Canonical JSON: sorted keys, no whitespace, so equal specs hash equal.

    ``20`` and ``20.0`` still serialise differently; that costs a needless
    rerun, never a stale reuse.
    """
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)


def frame_digest(value) -> str | None:
    """Digest of one loaded input: its values and its row/column labels.

    Numeric panels go through ``cache.array_digest``; tables with text columns
    (membership, fundamentals) through pandas' fixed-key row hash. The labels
    are hashed too, since ``array_digest`` sees only the numbers.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple, pd.Index)):
        return _sha1("\n".join(map(str, value)).encode())[:16]
    frame = value.to_frame() if isinstance(value, pd.Series) else value
    digest = hashlib.sha1()
    numeric = all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes)
    if numeric:
        digest.update(array_digest(frame).encode())
    else:
        rows = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        digest.update(rows.tobytes())
    digest.update("\n".join(map(str, frame.columns)).encode())
    digest.update("\n".join(map(str, frame.index)).encode())
    return digest.hexdigest()[:16]


def input_digests(data: dict) -> dict:
    """``{name: digest}`` for every entry of ``INPUT_KEYS`` (None when absent)."""
    return {key: frame_digest(data.get(key)) for key in INPUT_KEYS}


def _git(root: Path, *args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True,
                             text=True, check=True)
        return out.stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def source_files(root: Path = REPO_ROOT) -> list[str]:
    """The ``.py`` files whose content defines a backtest, relative to ``root``.

    Every file under ``pipeline/`` git tracks or would add (not ignored), plus
    ``run_experiment.py``. Without git (a copied tree) every ``.py`` there.
    """
    listed = _git(root, "ls-files", "--cached", "--others", "--exclude-standard",
                  "--", "pipeline", "run_experiment.py")
    if listed is None:
        files = [p.relative_to(root).as_posix() for p in (root / "pipeline").rglob("*.py")]
        files += ["run_experiment.py"] if (root / "run_experiment.py").exists() else []
    else:
        files = [line for line in listed.splitlines() if line.endswith(".py")]
    return sorted(f for f in set(files) if (root / f).is_file())


def code_identity(root: Path = REPO_ROOT) -> dict:
    """sha1 over the *contents* of the source files, plus the git state for the record.

    Hashing the working-tree contents rather than trusting the revision is
    what gives an uncommitted edit its own identity. The per-file hashes let
    a mismatch say which files changed.
    """
    root = Path(root)
    files = {name: _sha1((root / name).read_bytes())[:12] for name in source_files(root)}
    revision = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--", "pipeline", "run_experiment.py")
    return {"sha1": _sha1(spec_json(files).encode()),
            "files": files,
            "git_revision": revision.strip() if revision else None,
            "dirty": bool(status.strip()) if status is not None else None}


def package_version(package: str) -> str | None:
    """Installed version of a distribution; ``"python"`` is the interpreter."""
    if package == "python":
        return platform.python_version()
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def dependency_versions() -> dict:
    return {package: package_version(package) for package in ("python", *DEPENDENCIES)}


# ---------------------------------------------------------------------------
# Fit-cache namespaces
# ---------------------------------------------------------------------------

def fit_namespace(fit: FitIdentity, root: Path = REPO_ROOT) -> str:
    """Short sha1 over the contents of ``fit.sources`` and ``fit.packages``' versions.

    A fit is only reusable by the code that produced it, so this is the
    folder its entries are filed under (``pipeline/cache.py``): an edit to one
    of those files, or another version of one of those packages, is a new,
    empty namespace.
    """
    parts = {"sources": {name: _sha1((Path(root) / name).read_bytes())
                         for name in fit.sources},
             "packages": {package: package_version(package) for package in fit.packages}}
    return _sha1(spec_json(parts).encode())[:12]


def fit_cache_namespaces(root: Path = REPO_ROOT, fits=FIT_IDENTITIES) -> dict:
    """``{kind: namespace}`` for every persisted fit kind, as the code stands now."""
    return {fit.kind: fit_namespace(fit, root) for fit in fits}


def fit_cache(directory: Path) -> DiskCache:
    """The shared fit cache at ``directory``, opened on today's namespaces.

    The one way a run (or a script sharing the run's cache) should open it.
    """
    return DiskCache(directory, namespaces=fit_cache_namespaces())


def run_identity(cov_spec, ret_spec, bt_spec, data_spec, data: dict, *,
                 inputs: dict = None, code: dict = None) -> dict:
    """Everything a strategy's output depends on, as one JSON-ready dict.

    ``inputs`` and ``code`` are the same for every strategy of a run, so the
    runner computes them once and passes them in; left out, they are computed
    here.
    """
    spec = canonical_spec(cov_spec, ret_spec, bt_spec, data_spec)
    return {"manifest_version": MANIFEST_VERSION,
            "spec": spec,
            "spec_sha1": _sha1(spec_json(spec).encode()),
            "inputs": inputs if inputs is not None else input_digests(data),
            "code": code if code is not None else code_identity(),
            "dependencies": dependency_versions()}


# ---------------------------------------------------------------------------
# The manifest file
# ---------------------------------------------------------------------------

def manifest_path(bt_dir: Path) -> Path:
    return Path(bt_dir) / MANIFEST_FILE


def read_manifest(bt_dir: Path) -> dict | None:
    path = manifest_path(bt_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def manifest_outputs(bt_dir: Path) -> dict:
    """``{file name: path}`` of the outputs the strategy's manifest lists.

    The only way anything should find a strategy's outputs: a file the
    manifest does not list belongs to no finished run. Empty when there is no
    manifest (never run, or interrupted).
    """
    manifest = read_manifest(bt_dir)
    if manifest is None:
        return {}
    return {name: Path(bt_dir) / name for name in manifest.get("outputs", {})}


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(bt_dir: Path, identity: dict, *, started: datetime,
                   finished: datetime, command: str, panel_end,
                   n_solver_fallbacks: int) -> dict:
    """Write ``manifest.json`` for a finished run; call it after every output.

    ``bt_dir`` is the run's clean staging directory, so every file in it is
    this run's: ``outputs`` lists them all, each with its sha1. Written to a
    temporary file and moved into place with ``os.replace``, so a reader sees
    no manifest or a whole one.
    """
    bt_dir = Path(bt_dir)
    outputs = {path.name: file_sha1(path)
               for path in sorted(bt_dir.iterdir())
               if path.is_file() and path.name != MANIFEST_FILE
               and not path.name.endswith(".tmp")}
    manifest = {**identity,
                "command": command,
                "started": started.isoformat(timespec="seconds"),
                "finished": finished.isoformat(timespec="seconds"),
                "runtime_seconds": round((finished - started).total_seconds(), 1),
                "panel_end": str(pd.Timestamp(panel_end).date()) if panel_end is not None else None,
                "n_solver_fallbacks": int(n_solver_fallbacks),
                "outputs": outputs}
    fd, tmp_path = tempfile.mkstemp(dir=bt_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
        os.replace(tmp_path, manifest_path(bt_dir))
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return manifest


# ---------------------------------------------------------------------------
# Staging and publishing a run's output set
# ---------------------------------------------------------------------------

def staging_dir(bt_dir: Path) -> Path:
    """A clean ``backtest.tmp-<pid>`` directory beside ``bt_dir`` to run into.

    It stands in for the strategy directory: ``run_walk_forward`` writes its
    files into ``<staging>/backtest``, exactly as it would under the real one,
    and that is the output set ``publish`` moves into place. Emptied first, in
    case an earlier run of this process died there.
    """
    staged = Path(bt_dir).with_name(f"{Path(bt_dir).name}.tmp-{os.getpid()}")
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    return staged


def publish(staged: Path, bt_dir: Path) -> None:
    """Replace ``bt_dir`` with the finished output set under ``staged``.

    Two renames: the old ``backtest/`` out of the way, the staged one into
    its place; then the old one and the staging directory are deleted.
    Between the renames there is no ``backtest/`` at all, which a reader takes
    as "never run", never as a mix of two runs. The staged set must already
    hold its manifest.
    """
    staged, bt_dir = Path(staged), Path(bt_dir)
    finished = staged / bt_dir.name
    if read_manifest(finished) is None:
        raise ValueError(f"{finished} has no manifest; only a finished run is published")
    retired = bt_dir.with_name(f"{bt_dir.name}.old-{os.getpid()}")
    shutil.rmtree(retired, ignore_errors=True)
    if bt_dir.exists():
        os.replace(bt_dir, retired)
    os.replace(finished, bt_dir)
    shutil.rmtree(retired, ignore_errors=True)
    shutil.rmtree(staged, ignore_errors=True)


# ---------------------------------------------------------------------------
# The reuse rule
# ---------------------------------------------------------------------------

def _changed_keys(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Dotted paths of the leaves that differ between two nested dicts."""
    changed = []
    for key in sorted(set(old) | set(new), key=str):
        a, b = old.get(key), new.get(key)
        path = f"{prefix}{key}"
        if isinstance(a, dict) and isinstance(b, dict):
            changed += _changed_keys(a, b, path + ".")
        elif a != b:
            changed.append(f"{path} {a!r} -> {b!r}")
    return changed


def _first(items: list, n: int = 3) -> str:
    more = f" (+{len(items) - n} more)" if len(items) > n else ""
    return ", ".join(items[:n]) + more


def environment_changes(recorded: dict, current: dict) -> list[str]:
    """``["cvxpy 1.7.0 -> 1.8.0", ...]``: the packages whose versions differ."""
    return [f"{package} {recorded.get(package)} -> {current.get(package)}"
            for package in sorted(set(recorded) | set(current))
            if recorded.get(package) != current.get(package)]


def reuse_decision(bt_dir: Path, identity: dict, *,
                   across_environments: bool = False) -> tuple[bool, str]:
    """``(reuse, why)`` for one strategy's saved output against ``identity``.

    Reused only when a manifest exists, its version, spec sha1, code sha1,
    every input digest and every numerical package version equal the current
    ones, every output file it lists is still there unchanged, and no file it
    does not list is there. Anything else is a rerun, and ``why`` names the
    first component that differed.

    ``across_environments`` (``--reuse-across-environments``) is the explicit
    override for the package versions alone: the output is reused, and
    ``why`` names the versions that differ.
    """
    manifest = read_manifest(bt_dir)
    if manifest is None:
        return False, "no manifest (never run, interrupted, or saved before manifests)"
    if manifest.get("manifest_version") != identity["manifest_version"]:
        return False, (f"manifest version {manifest.get('manifest_version')} "
                       f"-> {identity['manifest_version']}")
    if manifest.get("spec_sha1") != identity["spec_sha1"]:
        changed = _changed_keys(manifest.get("spec", {}), identity["spec"])
        return False, f"spec changed: {_first(changed) or 'unknown fields'}"
    if manifest.get("code", {}).get("sha1") != identity["code"]["sha1"]:
        old_files = manifest.get("code", {}).get("files", {})
        new_files = identity["code"]["files"]
        changed = [name for name in sorted(set(old_files) | set(new_files))
                   if old_files.get(name) != new_files.get(name)]
        return False, f"code changed: {_first(changed) or 'unknown files'}"
    old_inputs = manifest.get("inputs", {})
    moved = [key for key in identity["inputs"]
             if old_inputs.get(key) != identity["inputs"][key]]
    if moved:
        return False, f"inputs changed: {_first(moved, 6)}"
    environment = environment_changes(manifest.get("dependencies", {}),
                                      identity.get("dependencies", {}))
    if environment and not across_environments:
        return False, f"environment changed: {_first(environment)}"
    listed = manifest.get("outputs", {})
    for name, sha1 in listed.items():
        path = Path(bt_dir) / name
        if not path.exists():
            return False, f"output {name} is missing"
        if file_sha1(path) != sha1:
            return False, f"output {name} was modified after the run"
    unlisted = sorted(path.name for path in Path(bt_dir).iterdir()
                      if path.name != MANIFEST_FILE and path.name not in listed)
    if unlisted:
        return False, f"files the manifest does not list: {_first(unlisted)}"
    if "oos_returns.parquet" not in manifest.get("outputs", {}):
        return False, "manifest lists no oos_returns.parquet"
    if environment:
        return True, f"environment differs, reused on request: {_first(environment)}"
    return True, "spec, code, inputs and environment match the manifest"
