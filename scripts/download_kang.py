#!/usr/bin/env python3
"""Download Kang et al. 2018 GSE96583 batch-2 matrices from GEO."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io import download_kang_geo


def main() -> None:
    raw_dir = download_kang_geo()
    print(f"GEO files ready in {raw_dir}")


if __name__ == "__main__":
    main()
