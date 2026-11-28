#!/usr/bin/env python3
"""Run prepare → extract → train modalities → fusion → eval end-to-end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print("\n==>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--skip-extract", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test feature extract limit")
    args = parser.parse_args()
    py = sys.executable
    cfg_args = ["--config", args.config] if args.config else []

    run([py, str(SCRIPTS / "prepare_data.py"), *cfg_args])
    if not args.skip_extract:
        extract_cmd = [py, str(SCRIPTS / "extract_features.py"), *cfg_args]
        if args.limit:
            extract_cmd += ["--limit", str(args.limit)]
        run(extract_cmd)
    run([py, str(SCRIPTS / "train_modality.py"), *cfg_args])
    run([py, str(SCRIPTS / "train_fusion.py"), *cfg_args])
    run([py, str(SCRIPTS / "eval.py"), *cfg_args])
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
