"""Build web-ready pages for the course and documents in site/."""

import argparse
import html
import os
import re
import shutil
from pathlib import Path
from urllib.parse import urldefrag

import markdown
import nbformat
from bs4 import BeautifulSoup
from nbconvert import HTMLExporter
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/default741/spotify-data-analysis/blob/main/"
SITE_NAME = "What explains a song's streams?"
MARKER = ".generated-site"

# Source file in the project -> page in the site.
PAGES = {
    "course/README.md": "index.html",
    "course/changes.md": "changes.html",
    "docs/learning-guide.md": "learning-guide.html",
    "docs/reports/README.md": "reports/index.html",
    "whitepaper.md": "whitepaper.html",
}
FILES = {
    "whitepaper.pdf": "whitepaper.pdf",
    "slides/spotify-streams.pptx": "spotify-streams.pptx",
    "LICENSE": "LICENSE.txt",
}
NAVIGATION = [
    ("Course", "index.html"),
    ("Learning guide", "learning-guide.html"),
    ("Whitepaper", "whitepaper.html"),
    ("Reports", "reports/index.html"),
    ("Slides", "spotify-streams.pptx"),
]


def find_pages() -> dict[str, str]:
    """Return every source file and the page it becomes."""
    pages = dict(PAGES)
    for path in sorted((ROOT / "course" / "lessons").glob("*.md")):
        pages[f"course/lessons/{path.name}"] = f"lessons/{path.stem}.html"
    for path in sorted((ROOT / "course" / "notebooks").glob("*.ipynb")):
        pages[f"course/notebooks/{path.name}"] = f"notebooks/{path.stem}.html"
    for path in sorted((ROOT / "docs" / "reports").glob("0*.md")):
        pages[f"docs/reports/{path.name}"] = f"reports/{path.stem}.html"
    return pages


def slug(text: str) -> str:
    """Create the same heading anchor as GitHub."""
    return re.sub(r"[^\w\- ]", "", text.lower()).strip().replace(" ", "-")


def render_markdown(path: Path) -> str:
    """Convert a Markdown file to HTML."""
    text = path.read_text(encoding="utf-8")
    text = text.replace("<details>", '<details markdown="1">')
    return markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "codehilite", "sane_lists", "md_in_html"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )


def render_notebook(path: Path) -> str:
    """Convert a saved notebook to HTML without running it."""
    notebook = nbformat.read(path, as_version=4)
    body, _ = HTMLExporter(template_name="basic").from_notebook_node(notebook)
    soup = BeautifulSoup(body, "html.parser")
    for element in soup.select(".anchor-link, .prompt, .jp-Collapser"):
        element.decompose()
    for element in soup.select(".jp-InputPrompt, .jp-OutputPrompt"):
        element.decompose()
    names = [
        found
        for cell in notebook.cells
        if cell.cell_type == "code"
        for found in re.findall(r'charts\.show\("\d+-([\w-]+)"', cell.source)
    ]
    for image, name in zip(soup.find_all("img"), names, strict=True):
        image["alt"] = f"Chart: {name.replace('-', ' ')}"
    note = (
        f'<p>This page shows the saved notebook. <a href="{path.name}">'
        "Download the notebook</a> to run it yourself.</p>"
    )
    title = soup.find("h1")
    title.insert_after(BeautifulSoup(note, "html.parser"))
    return str(soup)


def relative(target: str, page: str) -> str:
    """Return the link from one page to another file of the site."""
    return os.path.relpath(target, os.path.dirname(page) or ".").replace(os.sep, "/")


def fix_links(
    soup: BeautifulSoup, source: str, page: str, pages: dict[str, str]
) -> set[str]:
    """Point links and images to the site and return the images to copy.

    Links to files that are not part of the site lead to the repository.
    """
    targets = {**pages, **FILES}
    images = set()
    for tag, attribute in (("a", "href"), ("img", "src")):
        for element in soup.find_all(tag):
            link, anchor = urldefrag(element.get(attribute, ""))
            if not link or re.match(r"[a-z]+:", link):
                continue
            path = os.path.normpath(os.path.join(os.path.dirname(source), link))
            path = path.replace(os.sep, "/")
            if path == source.replace("\\", "/"):
                continue
            if source.endswith(".ipynb") and link == Path(source).name:
                continue
            if not (ROOT / path).exists():
                raise FileNotFoundError(f"{source} links to missing file {path}")
            if tag == "img":
                images.add(path)
                new = relative(path, page)
            elif path in targets:
                new = relative(targets[path], page)
            else:
                new = REPOSITORY + path
            element[attribute] = new + (f"#{anchor}" if anchor else "")
    return images


def finish(soup: BeautifulSoup, page: str) -> str:
    """Add anchors, scrollable tables and the page frame."""
    for heading in soup.find_all(["h1", "h2", "h3"]):
        heading["id"] = slug(heading.get_text())
    for table in soup.find_all("table"):
        table.attrs.pop("border", None)
        table.wrap(soup.new_tag("div", attrs={"class": "scroll", "tabindex": "0"}))
    title = html.escape(soup.find("h1").get_text())
    current = ' aria-current="page"'
    links = "".join(
        f'<a href="{relative(target, page)}"{current if target == page else ""}>'
        f"{name}</a>"
        for name, target in NAVIGATION
    )
    home = f'<a class="home" href="{relative("index.html", page)}">{SITE_NAME}</a>'
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="{relative("style.css", page)}">
</head>
<body>
<a class="skip" href="#content">Skip to content</a>
<header><nav aria-label="Main">{home}{links}</nav></header>
<main id="content">
{soup}
</main>
<footer><p>By Abde Manaaf Ghadiali. Independent project, not affiliated with Spotify,
Kaggle or George Washington University. Code and text: MIT License.</p></footer>
</body>
</html>
"""


def build(output: Path) -> int:
    """Write the whole site.

    Args:
        output: Folder for the site. It is replaced if this script created it.

    Returns:
        Number of pages written.

    Raises:
        FileExistsError: If the folder holds something else.
    """
    if output.exists():
        if not (output / MARKER).is_file():
            raise FileExistsError(f"{output} was not created by this script.")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / MARKER).write_text("Created by scripts/build_site.py\n", newline="\n")

    pages = find_pages()
    images: set[str] = set()
    for source, page in pages.items():
        path = ROOT / source
        is_notebook = path.suffix == ".ipynb"
        body = render_notebook(path) if is_notebook else render_markdown(path)
        soup = BeautifulSoup(body, "html.parser")
        images |= fix_links(soup, source, page, pages)
        target = output / page
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(finish(soup, page), encoding="utf-8", newline="\n")
        if is_notebook:
            shutil.copyfile(path, target.with_suffix(".ipynb"))
    for source, target in FILES.items():
        shutil.copyfile(ROOT / source, output / target)
    for image in images:
        (output / image).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / image, output / image)

    style = (ROOT / "scripts" / "site.css").read_text(encoding="utf-8")
    style += HtmlFormatter(style="default").get_style_defs(
        [".codehilite", ".highlight"]
    )
    # Keep the page's own background behind highlighted code.
    style += "\n.codehilite, .highlight { background: none; }\n"
    (output / "style.css").write_text(style, encoding="utf-8", newline="\n")
    return len(pages)


def main() -> None:
    """Read the command line and build the site."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    output = parser.parse_args().output
    print(f"Wrote {build(output)} pages to {output}")


if __name__ == "__main__":
    main()
