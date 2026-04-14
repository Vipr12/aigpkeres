"""
Remove caches and optional training log subfolders (aggressive cleanup helper).

Examples:
  python scripts/clean_artifacts.py
  python scripts/clean_artifacts.py --purge-log-runs
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def _rm_tree(p: Path, dry: bool) -> None:
    if not p.exists():
        return
    if dry:
        print("would remove:", p)
        return
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    else:
        p.unlink(missing_ok=True)


def _purge_pycache(root: Path, dry: bool) -> int:
    n = 0
    for d in root.rglob("__pycache__"):
        if d.is_dir():
            _rm_tree(d, dry)
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--purge-log-runs",
        action="store_true",
        help="Delete each subdirectory under log_dir/ (keeps files directly in log_dir/)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print actions without deleting",
    )
    args = ap.parse_args()
    dry = bool(args.dry_run)
    root = Path(__file__).resolve().parents[1]

    removed = 0
    for name in ("tmp", "results", ".pytest_cache", ".mypy_cache"):
        p = root / name
        if p.exists():
            _rm_tree(p, dry)
            removed += 1
            print(("would remove " if dry else "removed ") + str(p))

    n_pyc = _purge_pycache(root, dry)
    print(f"{'would purge' if dry else 'purged'} {n_pyc} __pycache__ directories")

    # Shared checkpoints / tooling — never removed by --purge-log-runs
    _keep_dirs = {"dynamics_ckpt"}

    log_dir = root / "log_dir"
    if args.purge_log_runs and log_dir.is_dir():
        for child in sorted(log_dir.iterdir()):
            if child.is_dir():
                if child.name in _keep_dirs:
                    continue
                _rm_tree(child, dry)
                print(("would remove run dir " if dry else "removed run dir ") + str(child))
            elif child.suffix in (".csv", ".npz", ".zip", ".png", ".json", ".txt"):
                if child.name not in ("live_dashboard.html",):
                    _rm_tree(child, dry)
                    print(("would remove " if dry else "removed ") + str(child))

    return 0


if __name__ == "__main__":
    sys.exit(main())
