"""
Generate Team T02 Git contribution table + weekly commit chart + exact command log.
Run: python scripts/contribution_report.py
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_git_log(since: str | None = None, branch: str = "HEAD") -> tuple[pd.DataFrame, pd.DataFrame]:
    cmd = [
        "git",
        "log",
        branch,
        "--no-merges",
        "--pretty=format:__COMMIT__|%aN|%aI|%s",
        "--numstat",
    ]
    if since:
        cmd.append(f"--since={since}")

    raw = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")

    author_stats = defaultdict(lambda: {"commits": 0, "lines_added": 0, "lines_deleted": 0, "weeks": set()})
    weekly_counts: dict[tuple[str, str], int] = defaultdict(int)

    current_author: str | None = None
    current_week: str | None = None

    for line in raw.splitlines():
        if line.startswith("__COMMIT__|"):
            parts = line.split("|", 3)
            author = parts[1].strip()
            dt = datetime.fromisoformat(parts[2].strip().replace("Z", "+00:00"))
            iso_year, iso_week, _ = dt.isocalendar()
            week_label = f"{iso_year}-W{iso_week:02d}"

            current_author = author
            current_week = week_label
            author_stats[author]["commits"] += 1
            author_stats[author]["weeks"].add(week_label)
            weekly_counts[(week_label, author)] += 1
        elif line.strip() and current_author is not None:
            cols = line.split("\t")
            if len(cols) >= 2:
                added_str, deleted_str = cols[0], cols[1]
                if added_str.isdigit():
                    author_stats[current_author]["lines_added"] += int(added_str)
                if deleted_str.isdigit():
                    author_stats[current_author]["lines_deleted"] += int(deleted_str)

    summary_rows = [
        {
            "author": author,
            "commits": s["commits"],
            "lines_added": s["lines_added"],
            "lines_deleted": s["lines_deleted"],
            "active_weeks": len(s["weeks"]),
        }
        for author, s in sorted(author_stats.items(), key=lambda kv: (-kv[1]["commits"], kv[0]))
    ]
    weekly_rows = [
        {"week": wk, "author": auth, "commits": cnt}
        for (wk, auth), cnt in sorted(weekly_counts.items())
    ]

    return pd.DataFrame(summary_rows), pd.DataFrame(weekly_rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No commits found._\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(lines) + "\n"


def plot_weekly_chart(weekly_df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if weekly_df.empty:
        print("[INFO] Skipping weekly chart (no commits matched).")
        return

    pivot = weekly_df.pivot_table(index="week", columns="author", values="commits", aggfunc="sum", fill_value=0)
    ax = pivot.plot(kind="bar", stacked=True, figsize=(10, 4.8))
    ax.set_title("Weekly Git Commits per Team Member (Non-Merge)")
    ax.set_xlabel("ISO Week")
    ax.set_ylabel("Commits")
    ax.legend(title="Author", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Git contribution report and weekly chart.")
    parser.add_argument("--since", type=str, default=None, help="Optional git --since date (e.g., 2026-11-01).")
    parser.add_argument("--branch", type=str, default="HEAD", help="Git ref/branch to inspect.")
    parser.add_argument("--out-csv", type=str, default="results/contribution_table.csv")
    parser.add_argument("--out-md", type=str, default="results/contribution_report.md")
    parser.add_argument("--out-fig", type=str, default="figures/contribution_weekly.png")
    args = parser.parse_args()

    cmd_str = "python " + " ".join(shlex.quote(a) for a in sys.argv)
    summary_df, weekly_df = parse_git_log(since=args.since, branch=args.branch)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)

    out_fig = Path(args.out_fig)
    plot_weekly_chart(weekly_df, out_fig)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    md_text = (
        "# Git Contribution Report\n\n"
        f"**Command used:** `{cmd_str}`\n\n"
        "## Per-Author Summary\n\n"
        + _df_to_markdown(summary_df)
        + f"\n**Weekly chart saved to:** `{out_fig}`\n"
    )
    out_md.write_text(md_text, encoding="utf-8")

    print(f"[OK] Saved {out_csv}, {out_md}, and {out_fig}")
    print(f"[Command] {cmd_str}")


if __name__ == "__main__":
    main()