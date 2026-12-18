"""Render the legacy publication figures from recorded numerical results."""

from __future__ import annotations

import argparse
from pathlib import Path

from publication import generate_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate manuscript figures from the archived SC-PSD result tables."
    )
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    generated = generate_all(args.root)
    print(f"Generated {len(generated)} manuscript figure sets.")
    for name in generated:
        print(f" - {name}")


if __name__ == "__main__":
    main()
