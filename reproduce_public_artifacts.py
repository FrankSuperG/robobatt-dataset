#!/usr/bin/env python3
# Author: Feng Guo
# Copyright (c) 2026 Feng Guo
# SPDX-License-Identifier: MIT

"""Regenerate all public figures and run the complete release validation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    code = Path(__file__).resolve().parent
    validator = [
        sys.executable,
        str(code / "validate_public_release.py"),
        "--dataset-root",
        str(root),
    ]
    native_validator = [
        sys.executable,
        str(code / "validate_native_motor_release.py"),
        "--dataset-root",
        str(root),
    ]
    subprocess.run(native_validator, check=True)
    subprocess.run(validator, check=True)
    subprocess.run(
        [
            sys.executable,
            str(code / "plot_publication_figures.py"),
            "--dataset-root",
            str(root),
        ],
        check=True,
    )
    subprocess.run([*validator, "--skip-checksums"], check=True)
    subprocess.run([*native_validator, "--skip-checksums"], check=True)


if __name__ == "__main__":
    main()
