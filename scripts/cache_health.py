#!/usr/bin/env python
"""What is in ``output/cache``, and how much of it a run can still reach.

Three things make a cached fit unreachable, and none of them deletes it:

* **The code or the numerical environment changed.** Every fit kind is filed
  under a *namespace*: a short hash of the source files that kind's fit is
  computed by and the versions of the packages it runs on (``FitIdentity``
  beside each ``_cache_key``; ``pipeline.run_manifest.fit_cache_namespaces``).
  An edit to those files or an upgrade of those packages moves every new
  entry to a fresh namespace, and the old one is never read again. The first
  table says, per kind and namespace, whether it is current.
* **The data moved.** Every fit key carries a digest of the return slice the
  fit was computed from (``pipeline.cache.array_digest``), so a data refresh
  orphans the entries whose data moved, inside the current namespace.
* **The configuration moved** (a style dropped, a different shrinkage): the
  same, for the keys that configuration no longer asks for.

That is the right trade — correctness first, disk second — but it wants a way
to see the cost and reclaim it, which is this script.

Two questions, answered to different depths:

* **What is here.** Entry count and size per kind and namespace, whether that
  namespace is current, plus the version constants that also gate the keys.
  Always reported, and cheap: a directory walk. A stale namespace can be
  deleted outright (``rm -rf`` the directory the table names).
* **What is reachable.** Rebuilding today's keys for a *configuration* and
  asking which files of the current namespace they name. Only the
  characteristic panels are checked this way — they are 95% of the bytes, and
  their key is a function of the date, the spec and the data, all of which
  this script can reconstruct (``CharacteristicFactorModel.panel_key``). The
  GARCH kind is not: its keys need the window's residuals, which means running
  the walk-forward. It is reported as counts and sizes only, and ``--prune``
  leaves it alone.

``--prune`` deletes the unreachable panel entries of the current namespace. It
is safe in the weak sense — anything deleted by mistake is simply recomputed —
but a full characteristic history is ~20 minutes of compute, so it prints what
it would remove and asks, unless ``--yes``.

Usage:
    python scripts/cache_health.py
    python scripts/cache_health.py --spec specs/champions.yaml
    python scripts/cache_health.py --prune
    python scripts/cache_health.py --no-reachability      # counts and sizes only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data import load_data                                 # noqa: E402
from pipeline.estimation import build_covariance_estimator          # noqa: E402
from pipeline.estimation.characteristic_panel import PANEL_VERSION  # noqa: E402
from pipeline.estimation.factor_models import CharacteristicFactorModel  # noqa: E402
from pipeline.run_manifest import fit_cache, fit_cache_namespaces   # noqa: E402
from pipeline.specs import load_spec, resolve_strategy              # noqa: E402
from run_experiment import CACHE_SUBDIR, OUTPUT_DIR, _data_config   # noqa: E402

DEFAULT_SPEC = Path("specs/champions.yaml")

# The version constants that sit in a key alongside the data digest, so the
# report says which generation of entry a directory holds.
VERSIONS = {"characteristic": ("PANEL_VERSION", PANEL_VERSION)}

# Kinds this script can rebuild keys for. The others are listed but never
# pruned — see the module docstring.
REACHABLE_KINDS = ("characteristic",)

# Cache-root subdirectories that are not fit caches, and what they are instead.
NOT_FITS = {"edgar": "raw EDGAR downloads (their own 7-day expiry)"}

# What a namespace is, per ``status``.
CURRENT, STALE, UNVERSIONED = "current", "stale", "stale (written before namespaces)"


def _mb(n_bytes: int) -> float:
    return n_bytes / 1024 ** 2


def inventory(cache_dir: Path, namespaces: dict) -> list:
    """One row per kind and namespace: ``(kind, namespace, files, status)``.

    A fit kind's entries live in ``<kind>/<namespace>/``; files directly
    under ``<kind>/`` are from before namespaces existed (``namespace`` is
    ``""``), and a kind with no fit identity is some other cache that shares
    the root (``NOT_FITS``) — reported with every file it holds, since a size
    report that left it out would describe a different disk from the one the
    user is looking at.
    """
    rows = []
    for kind_dir in sorted(p for p in cache_dir.iterdir() if p.is_dir()):
        kind = kind_dir.name
        if kind not in namespaces:
            files = sorted(p for p in kind_dir.rglob("*") if p.is_file())
            rows.append((kind, "", files, NOT_FITS.get(kind, "not a fit cache")))
            continue
        loose = sorted(p for p in kind_dir.iterdir() if p.is_file())
        if loose:
            rows.append((kind, "", loose, UNVERSIONED))
        for ns_dir in sorted(p for p in kind_dir.iterdir() if p.is_dir()):
            files = sorted(p for p in ns_dir.rglob("*") if p.is_file())
            status = CURRENT if ns_dir.name == namespaces[kind] else STALE
            rows.append((kind, ns_dir.name, files, status))
    return rows


def reachable_panel_paths(spec_path: Path, output_dir: Path) -> set:
    """Files today's keys name, over every strategy in the spec and every date.

    One prepared model per *distinct* characteristic configuration in the spec
    (two strategies that differ only in their return estimator share their
    panels, which is the whole point of the shared cache), and then one key per
    weekly date. The calendar is the full weekly index rather than the
    rebalance dates: a training window reaches back 104 weeks before the first
    rebalance, and a superset is the safe direction to err in — an extra key
    matches nothing, a missing one would mark a live entry an orphan.
    """
    spec = load_spec(spec_path)
    data = load_data(output_dir, _data_config(spec.data))
    # The clip is part of the key and the backtest, not the data layer, is what
    # normally puts it in the data dict (``run_walk_forward``).
    data = {**data, "max_weekly_return": spec.data.max_weekly_return}
    dates = data["weekly_ret"].index

    paths, seen = set(), set()
    cache = fit_cache(output_dir / CACHE_SUBDIR)
    for name in (spec.strategies or {"Baseline": {}}):
        cov_spec, _, _ = resolve_strategy(spec, name)
        model = build_covariance_estimator(cov_spec).factor_model
        if not isinstance(model, CharacteristicFactorModel):
            continue
        model.prepare(data, cache=None)
        signature = (tuple(model.styles), model.beta_shrink, model.industries,
                     model.industry_min_members)
        if signature in seen:
            continue
        seen.add(signature)
        print(f"  {name}: {len(dates)} dates")
        paths.update(cache.path_for(model.panel_key(date)) for date in dates)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC,
                        help="spec whose strategies define the reachable keys")
    parser.add_argument("--no-reachability", action="store_true",
                        help="report counts and sizes only (no data load)")
    parser.add_argument("--prune", action="store_true",
                        help="delete the unreachable entries of the kinds that can be checked")
    parser.add_argument("--yes", action="store_true", help="do not ask before deleting")
    args = parser.parse_args()

    cache_dir = args.output_dir / CACHE_SUBDIR
    if not cache_dir.is_dir():
        print(f"No cache directory at {cache_dir}.")
        return

    namespaces = fit_cache_namespaces()
    rows = inventory(cache_dir, namespaces)

    print(f"\n{cache_dir}")
    print(f"{'kind':<16}{'namespace':<14}{'entries':>9}{'size':>12}   status")
    stale_mb = 0.0
    for kind, namespace, files, status in rows:
        size = _mb(sum(p.stat().st_size for p in files))
        stale_mb += size if status in (STALE, UNVERSIONED) else 0.0
        name, value = VERSIONS.get(kind, ("", "")) if status == CURRENT else ("", "")
        version = f", {name} = {value}" if name else ""
        print(f"{kind:<16}{namespace or '-':<14}{len(files):>9}{size:>10.1f} MB"
              f"   {status}{version}")
    print(f"{'TOTAL':<30}{sum(len(r[2]) for r in rows):>9}"
          f"{_mb(sum(p.stat().st_size for r in rows for p in r[2])):>10.1f} MB")
    if stale_mb:
        print(f"\n{stale_mb:.1f} MB is stale and never read again. Delete a stale namespace "
              f"with rm -rf {cache_dir}/<kind>/<namespace>, pre-namespace entries with "
              f"find {cache_dir}/<kind> -maxdepth 1 -name '*.pkl' -delete.")

    if args.no_reachability:
        print("\nReachability not checked (--no-reachability).")
        return

    print(f"\nRebuilding today's keys from {args.spec} ...")
    reachable = reachable_panel_paths(args.spec, args.output_dir)

    current = {kind: files for kind, _, files, status in rows if status == CURRENT}
    orphans = []
    for kind in REACHABLE_KINDS:
        live = [p for p in current.get(kind, []) if p in reachable]
        dead = [p for p in current.get(kind, []) if p not in reachable]
        dead_mb = _mb(sum(p.stat().st_size for p in dead))
        print(f"\n{kind} (current namespace): {len(live)} reachable, {len(dead)} orphaned "
              f"({dead_mb:.1f} MB), {len(reachable)} keys asked for")
        orphans.extend(dead)
    unchecked = [k for k in current if k not in REACHABLE_KINDS]
    if unchecked:
        print(f"Not checked (keys need a walk-forward to rebuild): {', '.join(unchecked)}")

    if not args.prune:
        if orphans:
            print("\nRe-run with --prune to delete the orphans.")
        return
    if not orphans:
        print("\nNothing to prune.")
        return
    if not args.yes:
        answer = input(f"\nDelete {len(orphans)} orphaned entries? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Left alone.")
            return
    for path in orphans:
        path.unlink(missing_ok=True)
    print(f"Deleted {len(orphans)} entries.")


if __name__ == "__main__":
    main()
