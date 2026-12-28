"""Command line entry point: `spotify-streams <command>`."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from spotify_streams import data, quality
from spotify_streams.config import load_config
from spotify_streams.experiments import corrected, original

COMMANDS = ("download", "quality", "original", "corrected", "figures", "all", "course")


def _save(results: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {path}")


def _run(command: str, root: Path, jobs: int) -> None:
    configs = {
        name: load_config(root / "configs" / f"{name}.toml")
        for name in ("original", "corrected")
    }
    csv_path = root / configs["original"]["data"]["path"]
    results = root / "results"

    if command == "download" or (command == "all" and not csv_path.is_file()):
        print(f"Wrote {data.download(csv_path)}")
    if command == "download":
        return

    if command == "course":
        from spotify_streams.pipeline import charts, stages

        course = stages.prepare(root)
        stages.run_all(course)
        for path in charts.save_all(course, root / "figures" / "course"):
            print(f"Wrote {path}")
        return

    raw = data.load_raw(csv_path)
    if command in ("quality", "all"):
        _save(quality.summarise(raw), results / "quality.json")
    if command in ("original", "all"):
        scores = original.run(raw, configs["original"], jobs)
        _save(scores, results / "original.json")
        print(f"Original test R-squared: {scores['test']['r2']:.5f}")
    if command in ("corrected", "all"):
        scores = corrected.run(raw, configs["corrected"], jobs)
        _save(scores, results / "corrected.json")
        for name, values in scores["mean"].items():
            print(f"{name:28s} mean R-squared {values['r2']:.3f}")
    if command in ("figures", "all", "course"):
        from spotify_streams import visualization

        for path in visualization.save_all(raw, results, root / "figures"):
            print(f"Wrote {path}")


def main(arguments: list[str] | None = None) -> int:
    """Run one command.

    Args:
        arguments: Command line arguments; defaults to `sys.argv`.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="spotify-streams", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--root", type=Path, default=Path("."), help="project folder")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel processes")
    options = parser.parse_args(arguments)
    try:
        _run(options.command, options.root, options.jobs)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
