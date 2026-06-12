#!/usr/bin/env python3
"""Monitor the overnight LeWM sweep and write periodic analysis notes.

The monitor is intentionally conservative:
- it does not start a duplicate sweep if one is already running
- it restarts the sweep only when no sweep process is found and the expected
  number of inspected runs has not been reached
- it relies on sweep_lewm_overnight.sh skipping completed runs on restart
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def parse_args() -> argparse.Namespace:
    default_expected = int(os.environ.get("MAX_RUNS", "32"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=Path("outputs/jepa/overnight_lewm"))
    parser.add_argument(
        "--inspect-root",
        type=Path,
        default=Path("outputs/inspect_checkpoint_suite/overnight_lewm"),
    )
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/logs"))
    parser.add_argument("--interval-minutes", type=float, default=30.0)
    parser.add_argument("--expected-runs", type=int, default=default_expected)
    parser.add_argument("--max-restarts", type=int, default=10)
    parser.add_argument(
        "--sweep-cmd",
        nargs="+",
        default=["bash", "scripts/sweep_lewm_overnight.sh"],
        help="Command used to resume the sweep if it is not running.",
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="Only analyze; do not restart the sweep if it exits.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Write one analysis report and exit.",
    )
    return parser.parse_args()


def now_string() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def read_last_jsonl(path: Path) -> dict[str, Any] | None:
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except Exception:
        return None
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except Exception:
        return None


def sweep_processes() -> list[tuple[int, str]]:
    try:
        proc = subprocess.run(
            ["ps", "-eo", "pid,args"],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []
    rows: list[tuple[int, str]] = []
    self_pid = os.getpid()
    for line in proc.stdout.splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        pid_text, _, args = stripped.partition(" ")
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == self_pid:
            continue
        if "sweep_lewm_overnight.sh" not in args:
            continue
        if "monitor_lewm_sweep.py" in args:
            continue
        if "ps -eo" in args:
            continue
        rows.append((pid, args.strip()))
    return rows


def summarize_checkpoint_suites(inspect_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(inspect_root.glob("*/summary.json")):
        summary = read_json(summary_path)
        if not summary:
            continue
        best_pred = None
        best = None
        for row in summary.get("rows", []):
            if row.get("label") == "best_pred":
                best_pred = row
            elif row.get("label") == "best":
                best = row
        row = best_pred or best
        if not row:
            continue
        item = dict(row)
        item["run_name"] = summary_path.parent.name
        item["summary_path"] = str(summary_path)
        goal_time = float(item.get("goal_time_corr") or 0.0)
        goal_dist = -float(item.get("goal_distance_corr") or 0.0)
        action_all = float(item.get("action_real_better_all") or 0.0)
        action_shuffle = float(item.get("action_real_better_shuffled") or 0.0)
        action_reverse = float(item.get("action_real_better_reversed") or 0.0)
        pred_var = float(item.get("candidate_pred_variance") or 0.0)
        item["score"] = (
            0.35 * goal_time
            + 0.35 * goal_dist
            + 0.15 * action_all
            + 0.075 * action_shuffle
            + 0.075 * action_reverse
        )
        item["action_score"] = (action_all + action_shuffle + action_reverse) / 3.0
        item["pred_var"] = pred_var
        rows.append(item)
    return rows


def summarize_training_runs(out_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metrics_path in sorted(out_root.glob("*/metrics.jsonl")):
        last = read_last_jsonl(metrics_path)
        if not last:
            continue
        item = dict(last)
        item["run_name"] = metrics_path.parent.name
        item["metrics_path"] = str(metrics_path)
        try:
            item["mtime"] = metrics_path.stat().st_mtime
        except OSError:
            item["mtime"] = 0.0
        rows.append(item)
    rows.sort(key=lambda item: item.get("mtime", 0.0), reverse=True)
    return rows


def fmt_float(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "n/a"


def short_run(name: str, max_len: int = 82) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."


def build_report(args: argparse.Namespace, restarts: int) -> str:
    procs = sweep_processes()
    inspect_rows = summarize_checkpoint_suites(args.inspect_root)
    train_rows = summarize_training_runs(args.out_root)
    completed = len(inspect_rows)

    lines: list[str] = []
    lines.append("=" * 88)
    lines.append(f"LeWM sweep monitor report: {now_string()}")
    lines.append(f"sweep_running: {'yes' if procs else 'no'}")
    if procs:
        lines.append("sweep_pids: " + ", ".join(str(pid) for pid, _ in procs[:5]))
    lines.append(f"completed_inspects: {completed}/{args.expected_runs}")
    lines.append(f"training_runs_with_metrics: {len(train_rows)}")
    lines.append(f"monitor_restarts_used: {restarts}/{args.max_restarts}")

    if train_rows:
        latest = train_rows[0]
        lines.append("")
        lines.append("Latest training metrics:")
        lines.append(
            "  "
            + short_run(str(latest["run_name"]))
            + f" | epoch={latest.get('epoch', 'n/a')}"
            + f" train_pred={fmt_float(latest.get('train_pred_loss'))}"
            + f" val_pred={fmt_float(latest.get('val_pred_loss'))}"
            + f" train_sigreg={fmt_float(latest.get('train_sigreg_loss'))}"
            + f" val_sigreg={fmt_float(latest.get('val_sigreg_loss'))}"
            + f" pred_var={fmt_float(latest.get('pred_latent_variance'))}"
            + f" target_var={fmt_float(latest.get('target_latent_variance'))}"
        )

    if inspect_rows:
        ranked = sorted(inspect_rows, key=lambda item: item["score"], reverse=True)
        action_ranked = sorted(inspect_rows, key=lambda item: item["action_score"], reverse=True)
        lines.append("")
        lines.append("Top checkpoint-suite runs by combined goal/action score:")
        lines.append(
            "  score  g_time  g_dist  act_all  act_shuf act_rev  pred_var   run"
        )
        for item in ranked[:8]:
            lines.append(
                "  "
                + f"{fmt_float(item.get('score'), 3):>5} "
                + f"{fmt_float(item.get('goal_time_corr'), 3):>7} "
                + f"{fmt_float(-(item.get('goal_distance_corr') or 0.0), 3):>7} "
                + f"{fmt_float(item.get('action_real_better_all'), 3):>7} "
                + f"{fmt_float(item.get('action_real_better_shuffled'), 3):>8} "
                + f"{fmt_float(item.get('action_real_better_reversed'), 3):>7} "
                + f"{fmt_float(item.get('candidate_pred_variance'), 6):>9} "
                + short_run(str(item["run_name"]), 58)
            )

        lines.append("")
        lines.append("Best action-sensitive runs:")
        for item in action_ranked[:5]:
            lines.append(
                "  "
                + short_run(str(item["run_name"]), 72)
                + f" | act_all={fmt_float(item.get('action_real_better_all'), 3)}"
                + f" shuffled={fmt_float(item.get('action_real_better_shuffled'), 3)}"
                + f" reversed={fmt_float(item.get('action_real_better_reversed'), 3)}"
                + f" margin={fmt_float(item.get('action_margin'), 6)}"
            )

        best = ranked[0]
        lines.append("")
        lines.append("Current takeaways:")
        lines.append(
            "  Best overall so far: "
            + short_run(str(best["run_name"]), 68)
            + f" with score={fmt_float(best.get('score'), 3)}."
        )
        if float(best.get("action_real_better_all") or 0.0) < 0.35:
            lines.append(
                "  Action sensitivity is still weak: real actions are not beating all wrong-action baselines often enough."
            )
        else:
            lines.append(
                "  Action sensitivity is nontrivial: keep watching act_all, shuffled, and reversed together."
            )
        if float(best.get("candidate_pred_variance") or 0.0) < 1e-4:
            lines.append(
                "  Candidate prediction variance is tiny; if this dominates, the predictor may still be action-insensitive."
            )
    else:
        lines.append("")
        lines.append("No checkpoint-suite summaries yet. Waiting for first inspect output.")

    return "\n".join(lines) + "\n"


def write_report(report: str, analysis_log: Path, latest_log: Path) -> None:
    analysis_log.parent.mkdir(parents=True, exist_ok=True)
    with analysis_log.open("a") as f:
        f.write(report)
    latest_log.write_text(report)
    print(report, flush=True)


def maybe_restart_sweep(args: argparse.Namespace, restarts: int) -> int:
    if args.no_restart:
        return restarts
    if restarts >= args.max_restarts:
        return restarts
    if sweep_processes():
        return restarts
    completed = len(summarize_checkpoint_suites(args.inspect_root))
    if completed >= args.expected_runs:
        return restarts

    print(f"[{now_string()}] Sweep not running and incomplete; restarting.", flush=True)
    subprocess.Popen(args.sweep_cmd)
    return restarts + 1


def main() -> int:
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    analysis_log = args.log_dir / f"lewm_monitor_analysis_{stamp}.log"
    latest_log = args.log_dir / "lewm_monitor_latest.log"

    restarts = 0
    while True:
        restarts = maybe_restart_sweep(args, restarts)
        report = build_report(args, restarts)
        write_report(report, analysis_log, latest_log)
        if args.once:
            break
        time.sleep(max(args.interval_minutes, 0.1) * 60.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
