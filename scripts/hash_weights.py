"""
Compute SHA-256 fingerprints for model checkpoint files (.pth/.pt).
Examples:
  python scripts/hash_weights.py checkpoints/best_autoencoder.pth
  python scripts/hash_weights.py --dir checkpoints --append-csv results/checkpoints.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.utils import sha256_file  # noqa: E402


def collect_targets(files: list[str], directory: str | None) -> list[Path]:
    targets = [Path(f) for f in files]
    if directory:
        d = Path(directory)
        if not d.is_dir():
            raise FileNotFoundError(f"Directory not found: {d}")
        for ext in ("*.pth", "*.pt"):
            targets.extend(sorted(d.rglob(ext)))
    return sorted({p.resolve(): p for p in targets}.values(), key=lambda x: str(x))


def append_to_csv(rows: list[dict], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "path", "size_bytes", "sha256", "timestamp_utc"]

    existing_keys = set()
    if csv_path.is_file():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                existing_keys.add((r.get("filename"), r.get("sha256")))

    new_rows = [r for r in rows if (r["filename"], r["sha256"]) not in existing_keys]
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0

    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)
    print(f"[OK] Appended {len(new_rows)} new hash record(s) to {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute SHA-256 hashes for weight files.")
    parser.add_argument("files", nargs="*", help="One or more checkpoint file paths.")
    parser.add_argument("--dir", type=str, default=None, help="Directory to scan for *.pth/*.pt.")
    parser.add_argument("--append-csv", type=str, default=None, help="Optional CSV registry path.")
    args = parser.parse_args()

    targets = collect_targets(args.files, args.dir)
    if not targets:
        print("[INFO] No checkpoint files specified or found.")
        return

    now_utc = datetime.now(timezone.utc).isoformat()
    rows = []
    for p in targets:
        digest = sha256_file(p)
        size_b = p.stat().st_size
        print(f"{digest}  ({size_b / (1024 ** 2):.2f} MB)  {p}")
        rows.append(
            {
                "filename": p.name,
                "path": str(p),
                "size_bytes": size_b,
                "sha256": digest,
                "timestamp_utc": now_utc,
            }
        )

    if args.append_csv:
        append_to_csv(rows, Path(args.append_csv))


if __name__ == "__main__":
    main()