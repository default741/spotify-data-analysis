"""Execute the notebooks from top to bottom and save their outputs."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("course/notebooks", "notebooks")


def execute(path: Path) -> None:
    """Run one notebook in place and remove run-specific metadata.

    Args:
        path: Notebook to execute. An error in any cell stops the run.
    """
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=1800,
        coalesce_streams=True,
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    for cell in notebook.cells:
        cell.metadata = {}
    notebook.metadata["language_info"] = {"name": "python"}
    text = nbformat.writes(notebook).rstrip("\n") + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    """Execute the chosen notebooks in order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", default=FOLDERS)
    for folder in parser.parse_args().folders:
        for path in sorted((ROOT / folder).glob("*.ipynb")):
            print(f"Running {path.relative_to(ROOT)}", flush=True)
            execute(path)


if __name__ == "__main__":
    main()
