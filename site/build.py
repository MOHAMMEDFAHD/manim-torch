"""Build deepmanim.org from this repository.

    python site/build.py            # writes site/_build/public_html and site/_build/indexnow.json

Reads the films from gallery/_films.py, docs/gallery.md and docs/_static/gallery/,
release facts from CHANGELOG.md, and the encyclopedia pages from site/encyclopedia/.
Needs: pip install markdown pygments pillow, and rsvg-convert (librsvg2-bin) for share images.
"""
import shutil
import subprocess
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
REPO = SITE.parent
BUILD = SITE / "_build"
OUT = BUILD / "public_html"


def run(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    BUILD.mkdir(exist_ok=True)
    shutil.copytree(SITE / "static", OUT)                      # css, js, katex, logos, verification file
    catalogue = BUILD / "catalogue.json"
    run(SITE / "make_catalogue.py", SITE / "encyclopedia", REPO, catalogue)
    shutil.copytree(REPO / "docs/_static/gallery", OUT / "assets/films", dirs_exist_ok=True)
    run(SITE / "make_og.py", catalogue, OUT)                   # share images for every page
    run(SITE / "build_site.py", catalogue, SITE / "encyclopedia", REPO, OUT)
    pages = sum(1 for _ in OUT.rglob("*.html"))
    films = sum(1 for _ in (OUT / "manim-torch").glob("*.html")) - 1
    print(f"Built {pages} pages, {films} film pages, into {OUT}")


if __name__ == "__main__":
    main()
