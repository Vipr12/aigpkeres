"""
Live dashboard for SB3 / racing runs.

Reads episode_stats.csv from the active run (see log_dir/dashboard_active_run.txt
written by train_racing.py) or falls back to the newest run.

The CSV column time_oob_trunc is Gymnasium "truncated" (time limit / out-of-bounds),
NOT roll/pitch attitude — we do not truncate attitude in FlyThruGate.

Open live_dashboard.html in a browser (cache-busted); editor PNG previews often cache.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACTIVE_RUN_FILE = "dashboard_active_run.txt"

# Columns we need; time_oob_trunc OR legacy "truncated"
_EPISODE_COLS_BASE = [
    "episode",
    "timestep",
    "episode_reward",
    "gates_passed",
    "num_gates",
    "completed",
    "terminated",
]


def _read_episode_stats(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, on_bad_lines="skip", engine="python")
    except Exception:
        return pd.DataFrame()
    for c in _EPISODE_COLS_BASE:
        if c not in df.columns:
            return pd.DataFrame()
    if "time_oob_trunc" in df.columns:
        df["truncated"] = pd.to_numeric(df["time_oob_trunc"], errors="coerce")
    elif "truncated" in df.columns:
        df["truncated"] = pd.to_numeric(df["truncated"], errors="coerce")
    else:
        df["truncated"] = 0.0
    for c in _EPISODE_COLS_BASE:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["truncated"] = pd.to_numeric(df["truncated"], errors="coerce").fillna(0)
    out = df[_EPISODE_COLS_BASE + ["truncated"]].copy()
    out = out.dropna(subset=["timestep", "episode_reward"], how="any")
    return out


def _completion_trend(df: pd.DataFrame, win: int = 25) -> pd.Series:
    if "completed" not in df.columns or len(df) == 0:
        return pd.Series(dtype=float)
    return df["completed"].astype(float).rolling(win, min_periods=1).mean()


def _write_png_bytes(path: Path, png_bytes: bytes, staging_dir: Path | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if staging_dir is not None:
        staging_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".png", dir=str(staging_dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(png_bytes)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.replace(tmp, path)
            except OSError:
                shutil.copy2(tmp, path)
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            f.write(png_bytes)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    try:
        t = time.time()
        os.utime(path, (t, t))
    except OSError:
        pass


def _write_html_viewer(out_png: Path, refresh_sec: float) -> None:
    html_path = out_png.with_suffix(".html")
    png_name = out_png.name
    ms = max(int(refresh_sec * 1000), 500)
    body = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Training dashboard</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 16px; background: #111; color: #eee; }}
    #status {{ font-size: 14px; margin-bottom: 8px; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #333; }}
  </style>
</head>
<body>
  <div id="status">Loading…</div>
  <img id="dash" alt="dashboard"/>
  <script>
    const PNG = {png_name!r};
    function refresh() {{
      const img = document.getElementById('dash');
      img.onload = () => {{
        document.getElementById('status').textContent =
          'Updated ' + new Date().toLocaleString();
      }};
      img.onerror = () => {{
        document.getElementById('status').textContent =
          'Could not load ' + PNG + ' — open this HTML from the same folder as the PNG.';
      }};
      img.src = PNG + '?t=' + Date.now();
    }}
    refresh();
    setInterval(refresh, {ms});
  </script>
</body>
</html>
"""
    tmp = html_path.with_suffix(html_path.suffix + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, html_path)


def render_dashboard(run_dirs: list[Path], out_png: Path, *, staging_dir: Path | None) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    ax_reward = axs[0, 0]
    ax_gates = axs[0, 1]
    ax_comp = axs[1, 0]
    ax_text = axs[1, 1]

    summaries = []
    for rdir in run_dirs:
        run_name = rdir.name
        ep_df = _read_episode_stats(rdir / "episode_stats.csv")
        if len(ep_df) == 0:
            continue
        ep_df = ep_df.sort_values("timestep")
        ax_reward.plot(ep_df["timestep"], ep_df["episode_reward"], label=run_name, alpha=0.9)
        ax_gates.plot(ep_df["timestep"], ep_df["gates_passed"], label=run_name, alpha=0.9)
        comp = _completion_trend(ep_df, win=25)
        ax_comp.plot(ep_df["timestep"], comp, label=run_name, alpha=0.9)

        last = ep_df.iloc[-1]
        comp_rate = float(ep_df["completed"].astype(float).mean()) if "completed" in ep_df else 0.0
        summaries.append(
            (
                run_name,
                int(last["timestep"]),
                float(last["episode_reward"]),
                int(last["gates_passed"]),
                int(last["num_gates"]),
                comp_rate,
            )
        )

    ax_reward.set_title("Episode reward vs timestep")
    ax_reward.set_xlabel("timestep")
    ax_reward.set_ylabel("episode_reward")
    ax_reward.grid(alpha=0.3)

    ax_gates.set_title("Gates passed per episode vs timestep")
    ax_gates.set_xlabel("timestep")
    ax_gates.set_ylabel("gates_passed")
    ax_gates.grid(alpha=0.3)

    ax_comp.set_title("Completion rate (rolling 25 eps)")
    ax_comp.set_xlabel("timestep")
    ax_comp.set_ylabel("completion_rate")
    ax_comp.set_ylim(-0.02, 1.02)
    ax_comp.grid(alpha=0.3)

    if ax_reward.get_legend_handles_labels()[0]:
        ax_reward.legend(loc="best", fontsize=8)
        ax_gates.legend(loc="best", fontsize=8)
        ax_comp.legend(loc="best", fontsize=8)

    ax_text.axis("off")
    lines = [
        f"Runs plotted: {', '.join(s[0] for s in summaries) or '(none)'}",
        f"Wall time {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "time_oob_trunc = time limit or out-of-bounds only (NOT roll/pitch).",
        "",
        "Latest:",
    ]
    if not summaries:
        lines.append("No episode_stats.csv data.")
    for s in sorted(summaries, key=lambda x: x[0]):
        lines.append(
            f"{s[0]} | step={s[1]} | reward={s[2]:.1f} | gates={s[3]}/{s[4]} | comp={s[5]:.2f}"
        )
    ax_text.text(0.01, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=9)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, dpi=140, format="png")
    plt.close(fig)
    _write_png_bytes(out_png, buf.getvalue(), staging_dir=staging_dir)


def _latest_run_dir(log_dir: Path) -> list[Path]:
    best: Path | None = None
    best_mtime = -1.0
    for p in log_dir.iterdir():
        if not p.is_dir():
            continue
        ep = p / "episode_stats.csv"
        if not ep.exists():
            continue
        try:
            m = ep.stat().st_mtime
        except OSError:
            continue
        if m > best_mtime:
            best_mtime = m
            best = p
    return [best] if best is not None else []


def discover_run_dirs(log_dir: Path, mode: str, glob_pat: str | None) -> list[Path]:
    """
    mode:
      - active: dashboard_active_run.txt (from train_racing.py), else latest
      - latest: single run with newest episode_stats.csv mtime
      - all: every subdir with episode_stats.csv
      - glob: use glob_pat (e.g. racing_sb3_gui1 or racing_*)
    """
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return []

    if mode == "glob":
        if not glob_pat:
            return []
        return sorted(p for p in log_dir.glob(glob_pat) if p.is_dir() and (p / "episode_stats.csv").exists())

    if mode == "all":
        return sorted(
            p for p in log_dir.iterdir() if p.is_dir() and (p / "episode_stats.csv").exists()
        )

    if mode == "latest":
        return _latest_run_dir(log_dir)

    # active (default)
    active_file = log_dir / ACTIVE_RUN_FILE
    if active_file.exists():
        try:
            name = active_file.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        except OSError:
            name = ""
        if name:
            p = log_dir / name
            if p.is_dir() and (p / "episode_stats.csv").exists():
                return [p]
    return _latest_run_dir(log_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-mode",
        type=str,
        choices=("active", "latest", "all", "glob"),
        default="active",
        help=(
            "active = log_dir/dashboard_active_run.txt (written by train_racing.py), "
            "else newest episode_stats; latest = newest only; all = every run; glob = --runs-glob"
        ),
    )
    ap.add_argument(
        "--runs-glob",
        type=str,
        default="racing_sb3_*",
        help="Used only when --runs-mode glob (e.g. racing_sb3_gui1)",
    )
    ap.add_argument("--log-dir", type=str, default="log_dir")
    ap.add_argument("--out", type=str, default="log_dir/live_dashboard.png")
    ap.add_argument("--refresh-sec", type=float, default=5.0)
    ap.add_argument("--once", action="store_true", help="Render once and exit.")
    ap.add_argument("--no-html", action="store_true")
    ap.add_argument(
        "--staging-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Write PNG via temp dir first (helps OneDrive).",
    )
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    out_png = Path(args.out)
    staging = Path(args.staging_dir) if args.staging_dir else None

    mode = args.runs_mode
    glob_pat = args.runs_glob if mode == "glob" else None
    run_dirs = discover_run_dirs(log_dir, mode, glob_pat)
    if not run_dirs:
        print("No run dirs found under", log_dir, "mode=", mode)

    while True:
        run_dirs = discover_run_dirs(log_dir, mode, glob_pat)
        try:
            render_dashboard(run_dirs, out_png, staging_dir=staging)
            if not args.no_html:
                _write_html_viewer(out_png, refresh_sec=args.refresh_sec)
            print(
                "Dashboard OK | runs:",
                [p.name for p in run_dirs],
                "| PNG",
                out_png.resolve(),
                "| HTML",
                out_png.with_suffix(".html").resolve(),
            )
        except Exception as e:
            print("Dashboard update error:", e)
        if args.once:
            break
        time.sleep(max(args.refresh_sec, 0.5))


if __name__ == "__main__":
    main()
