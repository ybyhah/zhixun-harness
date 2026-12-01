#!/usr/bin/env python3
"""Measure one workspace-v2 round per task against locally mounted public projections."""
import sys

from local_sdk_test import main


if __name__ == "__main__":
    sys.argv[1:1] = ["--base", "base", "--rounds", "1"]
    raise SystemExit(main())
