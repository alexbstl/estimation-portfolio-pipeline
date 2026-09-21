#!/usr/bin/env python
"""What is in ``output/cache``, and how much of it a run can still reach.

Every fit key carries a digest of the return slice the fit was computed from
(``pipeline.cache.array_digest``), so a data refresh silently *orphans* the
entries whose data moved: they are never read again, they are never deleted
either, and the directory grows by a full rebuild each time. That is the right
trade — correctness first, disk second — but it wants a way to see the cost and
reclaim it, which is this script.

Two questions, answered to different depths:

* **What is here.** Entry count and size per kind, plus the version constants
  that also gate the keys. Always reported, and cheap: a directory walk.
* **What is reachable.** Rebuilding today's keys for a *configuration* and
  asking which files they name. Only the characteristic panels are checked
  this way — they are 95% of the bytes, and their key is a function of the
  date, the spec and the data, all of which this script can reconstruct
  (``CharacteristicFactorModel.panel_key``). The GARCH kinds are not: their
  keys need the window's active sub-universe and, for the factor fits, the
  fitted factor returns, which means running the walk-forward. Those two are
  reported as counts and sizes only, and ``--prune`` leaves them alone.

``--prune`` deletes the unreachable panel entries. It is safe in the weak
sense — anything deleted by mistake is simply recomputed — but a full
characteristic history is ~20 minutes of compute, so it prints what it would
remove and asks, unless ``--yes``.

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

from pipeline.cache import DiskCache                                # noqa: E402
from pipeline.data import load_data                                 # noqa: E402
from pipeline.estimation import build_covariance_estimator          # noqa: E402
from pipeline.estimation.characteristic_panel import PANEL_VERSION  # noqa: E402
from pipeline.estimation.factor_cov import FACTOR_GARCH_VERSION     # noqa: E402
from pipeline.estimation.factor_models import CharacteristicFactorModel  # noqa: E402
from pipeline.specs import load_spec, resolve_strategy              # noqa: E402
from run_experiment import CACHE_SUBDIR, OUTPUT_DIR, _data_config   # noqa: E402

DEFAULT_SPEC = Path("specs/champions.yaml")

# The version constants that sit in a key alongside the data digest, so the
# report says which generation of entry a directory holds.
VERSIONS = {"characteristic": ("PANEL_VERSION", PANEL_VERSION),
            "factor_garch": ("FACTOR_GARCH_VERSION", FACTOR_GARCH_VERSION)}

# Kinds this script can rebuild keys for. The others are listed but never
# pruned — see the module docstring.
REACHABLE_KINDS = ("characteristic",)


def _mb(n_bytes: int) -> float:
    return n_bytes / 1024 ** 2


def inventory(cache_dir: Path) -> dict:
    """``{kind: [paths]}`` for every subdirectory of the cache root.

    Every file, not only the ``.pkl`` a fit cache writes: ``edgar/`` under the
    same root is the raw-download cache the fundamentals puller keeps (gzipped
    JSON, its own 7-day expiry), and a size report that pretended it were empty
    would be describing a different disk from the one the user is looking at.
    """
    return {entry.name: sorted(p for p in entry.rglob("*") if p.is_file())
            for entry in sorted(cache_dir.iterdir()) if entry.is_dir()}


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
    cache = DiskCache(output_dir / CACHE_SUBDIR)
    for name in (spec.strategies or {"Baseline": {}}):
        cov_spec, _, _ = resolve_strategy(spec, name)
        model = build_covariance_estimator(cov_spec).factor_model
        if not isinstance(model, CharacteristicFactorModel):
            continue
        model.prepare(data, cache=None)
        signature = (tuple(model.styles), model.beta_shrink, model.industries,
                     model.industry_min_members, model.sector_fallback)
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

    kinds = inventory(cache_dir)
    sizes = {kind: sum(p.stat().st_size for p in paths) for kind, paths in kinds.items()}

    print(f"\n{cache_dir}")
    print(f"{'kind':<20}{'entries':>10}{'size':>12}   version")
    for kind, paths in kinds.items():
        name, value = VERSIONS.get(kind, ("", ""))
        version = f"{name} = {value}" if name else ""
        print(f"{kind:<20}{len(paths):>10}{_mb(sizes[kind]):>10.1f} MB   {version}")
    print(f"{'TOTAL':<20}{sum(len(p) for p in kinds.values()):>10}"
          f"{_mb(sum(sizes.values())):>10.1f} MB")

    if args.no_reachability:
        print("\nReachability not checked (--no-reachability).")
        return

    print(f"\nRebuilding today's keys from {args.spec} ...")
    reachable = reachable_panel_paths(args.spec, args.output_dir)

    orphans = []
    for kind in REACHABLE_KINDS:
        live = [p for p in kinds.get(kind, []) if p in reachable]
        dead = [p for p in kinds.get(kind, []) if p not in reachable]
        dead_mb = _mb(sum(p.stat().st_size for p in dead))
        print(f"\n{kind}: {len(live)} reachable, {len(dead)} orphaned "
              f"({dead_mb:.1f} MB), {len(reachable)} keys asked for")
        orphans.extend(dead)
    unchecked = [k for k in kinds if k not in REACHABLE_KINDS]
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
