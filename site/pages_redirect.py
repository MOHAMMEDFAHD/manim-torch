"""Build the GitHub Pages site as redirects to deepmanim.org.

The documentation now lives at https://deepmanim.org/docs/. This writes one small
page for every address the old Sphinx site had, each sending readers (and search
engines) to the same page on deepmanim.org, plus a 404 page that catches the rest.
The old images under _static/ are copied too, so links to them keep working.

    python site/pages_redirect.py OUT_DIR
"""

import html
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEW = "https://deepmanim.org/"
PAGES = {
    "index": "docs/",
    "api": "docs/api",
    "gallery": "manim-torch/",
    "film_standard": "docs/film-standard",
    "adding_a_film": "docs/adding-a-film",
    "trace_schema": "docs/trace-schema",
    "decisions": "docs/decisions",
    "genindex": "docs/api",
    "py-modindex": "docs/api",
    "search": "manim-torch/",
}

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to {url}</title>
<link rel="canonical" href="{url}">
<meta http-equiv="refresh" content="0; url={url}">
<script>location.replace({js} + location.hash);</script>
</head>
<body>
<p>The manim-torch documentation has moved to <a href="{url}">{url}</a>.</p>
</body>
</html>
"""


def page(target: str) -> str:
    url = NEW + target
    return TEMPLATE.format(url=html.escape(url), js=repr(url))


def main() -> None:
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "docs" / "_static", out / "_static")
    for name, target in PAGES.items():
        (out / f"{name}.html").write_text(page(target), encoding="utf-8")
    (out / "404.html").write_text(page("docs/"), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Wrote {len(PAGES) + 1} redirect pages to {out}")


if __name__ == "__main__":
    main()
