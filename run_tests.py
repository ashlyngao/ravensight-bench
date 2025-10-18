#!/usr/bin/env python3
"""Simple test runner script for RavenSight-Bench."""

import sys
import subprocess


def main():
    """Run tests using pytest."""
    # Default pytest args
    args = [
        sys.executable,  # Use current Python interpreter
        "-m",
        "pytest",
        "-v",
        "--cov=bench",
        "--cov-report=term-missing",
        "--cov-report=html",
    ]

    # Add any additional arguments passed to this script
    if len(sys.argv) > 1:
        args.extend(sys.argv[1:])
    else:
        args.append("tests/")

    # Run pytest
    print(f"Running: {' '.join(args)}")
    result = subprocess.run(args)

    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
