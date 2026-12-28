"""Build whitepaper.pdf from whitepaper.md with a Chromium-based browser."""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
BROWSERS = (
    "msedge",
    "chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
STYLE = """
@page { size: A4; margin: 20mm 20mm 22mm;
  @bottom-center { content: counter(page); font: 9pt Georgia, serif; color: #666; } }
body { font: 10.5pt/1.5 Georgia, "Times New Roman", serif; color: #191919; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 10pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p, ul, ol { margin: 0 0 8pt; }
li { margin-bottom: 3pt; }
a { color: #1757ac; text-decoration: none; overflow-wrap: anywhere; }
table { border-collapse: collapse; margin: 6pt 0 12pt; width: 100%;
  break-inside: avoid; font-size: 9.5pt; }
th, td { border-bottom: 0.5pt solid #c2c2c2; padding: 4pt 8pt 4pt 0; text-align: left; }
th { border-bottom: 1pt solid #191919; }
figure { margin: 10pt 0 14pt; break-inside: avoid; text-align: center; }
figure img { max-width: 80%; max-height: 105mm; }
figcaption { font-size: 9pt; color: #555; margin-top: 4pt; }
"""


def find_browser() -> str:
    """Return the first available browser.

    Raises:
        RuntimeError: If no supported browser is installed.
    """
    for name in BROWSERS:
        path = shutil.which(name) or (name if Path(name).is_file() else None)
        if path:
            return path
    raise RuntimeError("Install Microsoft Edge, Google Chrome or Chromium first.")


def to_html(source: Path) -> str:
    """Convert the Markdown file to a printable HTML page."""
    text = source.read_text(encoding="utf-8")
    title = text.splitlines()[0].removeprefix("# ")
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]*)" /></p>',
        r'<figure><img alt="\1" src="\2"><figcaption>\1</figcaption></figure>',
        body,
    )
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f'<base href="{source.parent.as_uri()}/"><title>{title}</title>'
        f"<style>{STYLE}</style></head><body>{body}</body></html>"
    )


def build(source: Path, output: Path) -> None:
    """Print the page to PDF.

    Args:
        source: Markdown file.
        output: PDF file to write.

    Raises:
        RuntimeError: If the browser does not produce a file.
    """
    # Edge may still hold files in its profile for a moment after it exits.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "page.html"
        page.write_text(to_html(source), encoding="utf-8")
        printed = Path(folder) / "page.pdf"
        command = [
            find_browser(),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--allow-file-access-from-files",
            f"--user-data-dir={Path(folder) / 'profile'}",
            f"--print-to-pdf={printed}",
            page.as_uri(),
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=120)
        if not printed.is_file():
            raise RuntimeError("The browser did not create a PDF.")
        shutil.copyfile(printed, output)


def main() -> int:
    """Read the command line and build the PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "whitepaper.md")
    parser.add_argument("--output", type=Path, default=ROOT / "whitepaper.pdf")
    options = parser.parse_args()
    try:
        build(options.source.resolve(), options.output.resolve())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {options.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
