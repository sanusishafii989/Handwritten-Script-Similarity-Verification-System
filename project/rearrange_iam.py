#!/usr/bin/env python3
"""Rearrange IAM-style dataset into per-writer subdirectories.

Usage examples:
  python project/rearrange_iam.py --src project/dataset --dst project/dataset_by_writer --copy
  python project/rearrange_iam.py -s dataset -d out -m    # move files

The script attempts to extract a writer id from filenames using a regex
pattern (default: r'^([a-z]\d{2})' for IAM filenames like a01-000u-00-00.png).
If no match is found it falls back to the immediate parent directory name,
then to 'unknown'. Supports dry-run, copy or move.
"""
from pathlib import Path
import argparse
import re
import shutil
import sys
import logging

def parse_args():
    p = argparse.ArgumentParser(description="Rearrange dataset by writer id")
    p.add_argument("--src", "-s", required=True, help="Source directory to scan")
    p.add_argument("--dst", "-d", required=True, help="Destination root directory")
    p.add_argument("--regex", "-r", default=r'^([a-z]\d{2})', help="Regex to extract writer id from filename (use a capturing group)")
    p.add_argument("--copy", action="store_true", help="Copy files instead of moving them")
    p.add_argument("--dry-run", action="store_true", dest="dry_run", help="Only print planned actions, do not copy/move")
    p.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    return p.parse_args()

def is_image(p: Path):
    return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".pgm", ".bmp"}

def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    src = Path(args.src)
    dst = Path(args.dst)
    if not src.exists():
        logging.error(f"Source not found: {src}")
        sys.exit(2)
    pattern = re.compile(args.regex)

    images = [p for p in src.rglob("*") if p.is_file() and is_image(p)]
    if not images:
        logging.info("No image files found under source directory.")
        return

    logging.info(f"Found {len(images)} image files; processing...")
    counts = {}
    for p in images:
        m = pattern.match(p.name)
        if m:
            writer = m.group(1)
        else:
            # fallback to immediate parent folder name
            writer = p.parent.name or "unknown"
        if not writer:
            writer = "unknown"

        dest_dir = dst / writer
        dest_dir_exists_before = dest_dir.exists()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / p.name

        action = "copy" if args.copy else "move"
        if args.dry_run:
            logging.info(f"[DRY-RUN] {action} {p} -> {dest_path}")
        else:
            if args.copy:
                shutil.copy2(p, dest_path)
            else:
                shutil.move(str(p), str(dest_path))
            logging.debug(f"{action}d {p} -> {dest_path}")

        counts[writer] = counts.get(writer, 0) + 1

    logging.info("Summary:")
    total = 0
    for w, c in sorted(counts.items()):
        logging.info(f"  writer={w}: {c} files")
        total += c
    logging.info(f"Total processed: {total}")

if __name__ == "__main__":
    main()
