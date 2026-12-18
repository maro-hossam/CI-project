"""
Generate CSV and Markdown summary tables automatically from results/runs/*.json.
Run: python scripts/generate_tables.py --runs-dir results/runs --out-dir results/tables
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.run_record import load_all_run_records  # noqa: E402

STUDY_TO_TABLE = {
    "step1_classifiers": "table_2_1_classifiers",
    "step2_optimisers": "table_2_2_optimisers",
    "step4_discriminator": "table_2_3_generators",
    "step3_4_comparison": "table_2_3_generators",
    "step5_usefulness": "table_2_4_usefulness",
}


def _flatten_record(rec: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": rec.get("run_id"),
        "study": rec.get("study"),
        "author": rec.get("author"),
        "model_name": rec.get("model_name"),
        "status": rec.get("status"),
        "seed": rec.get("seed"),
        "elapsed_sec": rec.get("elapsed_sec"),
        "peak_gpu_mb": rec.get("peak_gpu_mb"),
        "git_commit": rec.get("git_commit"),
        "ckpt_sha256": (rec.get("checkpoint") or {}).get("sha256"),
        "error_message": rec.get("error_message"),
    }
    for k, v in (rec.get("config") or {}).items():
        row[f"cfg_{k}"] = v
    for k, v in (rec.get("metrics") or {}).items():
        row[f"m_{k}"] = v
    return row


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Minimal Markdown renderer with no extra dependencies (no tabulate required)."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, r in df.iterrows():
        vals = [("" if pd.isna(v) else str(v)).replace("\n", " ").replace("|", "/") for v in r.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    csv_path = out_dir / f"{name}.csv"
    md_path = out_dir / f"{name}.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(_df_to_markdown(df), encoding="utf-8")
    print(f"[OK] Saved {csv_path} and {md_path} ({len(df)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Milestone 2 tables from JSON run records.")
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--out-dir", type=str, default="results/tables")
    args = parser.parse_args()

    records = load_all_run_records(args.runs_dir)
    if not records:
        print(f"[INFO] No JSON run records found in '{args.runs_dir}' yet.")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_all = pd.DataFrame([_flatten_record(r) for r in records])
    _save_table(df_all, out_dir, "all_runs_summary")

    # Group by target report table name
    grouped: dict[str, list[pd.DataFrame]] = {}
    for study, sub_df in df_all.groupby("study"):
        table_name = STUDY_TO_TABLE.get(str(study), f"study_{study}")
        grouped.setdefault(table_name, []).append(sub_df)

    for table_name, parts in sorted(grouped.items()):
        merged = pd.concat(parts, ignore_index=True)
        _save_table(merged, out_dir, table_name)


if __name__ == "__main__":
    main()