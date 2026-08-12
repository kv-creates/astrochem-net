#!/usr/bin/env python
"""Unified training script for all levels."""

import argparse
import subprocess
import sys
from pathlib import Path


def train_level(level: int, config_override: str = None):
    """Train a specific level."""
    script_map = {
        1: "train_level1.py",
        2: "train_level2.py",
        3: "train_level3.py",
        4: "train_level4.py",
    }

    if level not in script_map:
        raise ValueError(f"Invalid level: {level}")

    script = Path(__file__).parent / script_map[level]
    cmd = [sys.executable, str(script)]
    if config_override:
        cmd.extend(config_override.split())

    print(f"Training Level {level}...")
    subprocess.run(cmd, check=True)


def train_progressive(start_level: int = 1, end_level: int = 4):
    """Train levels progressively, using previous level checkpoints."""
    for level in range(start_level, end_level + 1):
        print(f"\n{'='*60}")
        print(f"TRAINING LEVEL {level}")
        print(f"{'='*60}")
        train_level(level)
        print(f"Level {level} complete!\n")


def main():
    parser = argparse.ArgumentParser(description="Train AstroChem-Net levels")
    parser.add_argument("--level", type=int, choices=[1, 2, 3, 4], help="Specific level to train")
    parser.add_argument("--progressive", action="store_true", help="Train all levels progressively")
    parser.add_argument("--start", type=int, default=1, help="Start level for progressive")
    parser.add_argument("--end", type=int, default=4, help="End level for progressive")
    parser.add_argument("--config", type=str, help="Config overrides")

    args = parser.parse_args()

    if args.progressive:
        train_progressive(args.start, args.end)
    elif args.level:
        train_level(args.level, args.config)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()