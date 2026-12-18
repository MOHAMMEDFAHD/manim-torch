"""Merge the 196-concept encyclopedia with the released manim-torch films.

Usage: python make_catalogue.py <old_public_html> <manim_torch_repo> <out_json>
"""
import html
import json
import re
import sys
from pathlib import Path

OLD, REPO, OUT = map(Path, sys.argv[1:4])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from changelog import latest_release  # noqa: E402

VERSION, RELEASED = latest_release(REPO / "CHANGELOG.md")
GH = "https://github.com/MOHAMMEDFAHD/manim-torch"
COLAB = "https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main"

DOMAINS = {
    "T": ("Tensors", "foundations"), "L": ("Linear algebra", "foundations"),
    "D": ("Differentiation", "foundations"), "Q": ("Spectral methods", "foundations"),
    "P": ("Probability", "ml"), "I": ("Information theory", "ml"),
    "N": ("Numerics", "ml"), "O": ("Optimization", "ml"),
    "NN": ("Network layers", "dl"), "C": ("Convolution", "dl"),
    "S": ("Sequences", "dl"), "A": ("Attention", "dl"), "X": ("Systems", "dl"),
}


def text(fragment):
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


# --- concepts from the old catalogue table --------------------------------
cat = (OLD / "concepts/index.html").read_text()
rows = re.findall(r'<tr data-domain="([^"]+)" data-status="([^"]+)" data-difficulty="([^"]+)" '
                  r'data-priority="([^"]+)" data-text="([^"]*)">(.*?)</tr>', cat, re.S)
concepts = []
for dom, status, diff, prio, search, body in rows:
    cells = re.findall(r"<td[^>]*>(.*?)</td>", body, re.S)
    cid, title, rel = text(cells[0]), text(cells[1]), text(cells[2])
    slug = cid.lower().replace(".", "")
    page = (OLD / "concepts" / f"{slug}.html")
    lead = ""
    if page.exists():
        m = re.search(r'<meta name="description" content="([^"]*)"', page.read_text())
        lead = html.unescape(m.group(1)) if m else ""
    concepts.append({
        "id": cid, "slug": slug, "title": title, "domain": dom,
        "domain_name": DOMAINS[dom][0], "track": DOMAINS[dom][1],
        "difficulty": diff, "priority": prio, "entry": status,
        "relation": rel, "lead": lead, "search": html.unescape(search),
        "page": page.exists(),
    })

# --- released films from the repo ------------------------------------------
films_py = (REPO / "gallery/_films.py").read_text()
registry = {fid: scene for fid, scene in re.findall(r'FilmEntry\("(\w+)", "\w+", "(\w+)"', films_py)}
gallery = (REPO / "docs/gallery.md").read_text()
sections = re.split(r"^## ", gallery, flags=re.M)[1:]
films = {}
for sec in sections:
    head, rest = sec.split("\n", 1)
    m = re.match(r"([A-Z]+)\.(\d+) (.+)", head.strip())
    fid_m = re.search(r"gallery/(\w+)\.py", rest)
    if not (m and fid_m):
        continue
    cid = f"{m.group(1)}.{m.group(2)}"
    fid = fid_m.group(1)
    paras = [p.strip() for p in rest.split("\n\n") if p.strip()]
    summary = next(p for p in paras if not p.startswith(("!", "-")))
    films[cid] = {
        "file": fid, "title": m.group(3).strip(), "scene": registry.get(fid, ""),
        "summary": " ".join(summary.split()),
        "poster": f"assets/films/{fid}.png", "preview": f"assets/films/{fid}.gif",
        "video": None,  # set to "assets/films/<file>.mp4" when the 1080p render is uploaded
        "captions": None,
        "source": f"{GH}/blob/main/gallery/{fid}.py",
        "notebook": f"{GH}/blob/main/notebooks/{fid}.ipynb",
        "colab": f"{COLAB}/notebooks/{fid}.ipynb",
    }

order = ["T", "L", "D", "Q", "P", "I", "N", "O", "NN", "C", "S", "A", "X"]
for c in concepts:
    c["film"] = films.get(c["id"])
    c["status"] = "released" if c["film"] else ("written" if c["entry"] in ("written", "pilot") else "planned")
missing = set(films) - {c["id"] for c in concepts}
assert not missing, missing

data = {
    "schema": "deepmanim-catalogue/1",
    "package": {"name": "manim-torch", "version": VERSION, "released": RELEASED,
                "pypi": "https://pypi.org/project/manim-torch/", "repo": GH,
                "docs": "https://mohammedfahd.github.io/manim-torch/"},
    "tracks": {
        "foundations": {"name": "Mathematical foundations", "short": "Foundations",
                        "domains": ["T", "L", "D", "Q"]},
        "ml": {"name": "Machine learning", "short": "Machine Learning", "domains": ["P", "I", "N", "O"]},
        "dl": {"name": "Deep learning", "short": "Deep Learning", "domains": ["NN", "C", "S", "A", "X"]},
    },
    "domains": {k: {"name": v[0], "track": v[1]} for k, v in DOMAINS.items()},
    "items": sorted(concepts, key=lambda c: (order.index(c["domain"]), int(re.sub(r"\D", "", c["id"])))),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1))
print(len(concepts), "concepts,", len(films), "films,", sum(c["page"] for c in concepts), "pages")
from collections import Counter
print(Counter(c["status"] for c in concepts), Counter(c["track"] for c in concepts))
