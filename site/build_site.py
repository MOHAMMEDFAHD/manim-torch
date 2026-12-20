"""Build the DeepManim website (deepmanim.org) into a static public_html folder.

Inputs
  catalogue.json      concepts + released films (make_catalogue.py)
  old public_html     the encyclopedia pages, re-wrapped in the new layout
  manim-torch repo    docs, changelog and source for the API reference

Usage: python build_site.py <catalogue.json> <encyclopedia_dir> <repo> <public_html>

The output folder must already hold assets/ (css, js, img, katex): the script
writes the HTML pages, data/, sitemap.xml and the film media, and leaves the
rest of assets/ alone.
"""
from __future__ import annotations

import ast
import html
import json
import re
import shutil
import sys
from pathlib import Path

import markdown

CAT_PATH, OLD, REPO, OUT = map(Path, sys.argv[1:5])
CAT = json.loads(CAT_PATH.read_text())
ITEMS = CAT["items"]
PKG = CAT["package"]
TRACKS = CAT["tracks"]
DOMAINS = CAT["domains"]
GH = PKG["repo"]
SITE = "https://deepmanim.org/"
BUILD_DATE = __import__("datetime").date.today().isoformat()
BUILDER = "https://programming-ocean.com/founder"
FILMS = [c for c in ITEMS if c["film"]]
for _c in FILMS:  # page address uses hyphens (t04-strides); media files keep the repo names
    _c["film"]["page"] = _c["film"]["file"].replace("_", "-")
BY_ID = {c["id"]: c for c in ITEMS}
TRACK_PAGES = {"foundations": "foundations.html", "ml": "machine-learning.html", "dl": "deep-learning.html"}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from changelog import parse as parse_changelog  # noqa: E402

_RELEASES, _FILM_RELEASE, CHANGELOG_ORDER = parse_changelog(REPO / "CHANGELOG.md")

esc = html.escape
def _asset_version():
    """Changes whenever a stylesheet or script changes, so browsers fetch the new files."""
    import hashlib
    h = hashlib.sha1()
    for f in ("assets/css/deepmanim.css", "assets/css/site.css", "assets/js/site.js", "assets/js/gallery.js"):
        h.update((OUT / f).read_bytes())
    return "?v=" + h.hexdigest()[:10]


V = _asset_version()


def rich(text):
    """Escape text and turn `code` spans into <code>."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


RELEASE_DATE = {("main (next release)" if v.lower() == "unreleased" else v): (d or BUILD_DATE) for v, d in _RELEASES}
_OLDEST = _RELEASES[-1][0] if _RELEASES else "0.1.0"


def since(cid):
    """The release a film first appeared in, read from CHANGELOG.md."""
    v = _FILM_RELEASE.get(cid, _OLDEST)
    return "main (next release)" if v.lower() == "unreleased" else v


# ---------------------------------------------------------------- icons
def icon(name, cls="icon"):
    paths = {
        "github": '<path fill="currentColor" stroke="none" d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.11.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.34-1.28-1.7-1.28-1.7-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.83 1.19 3.09 0 4.41-2.69 5.38-5.26 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.68.8.56A11.5 11.5 0 0 0 12 .5Z"/>',
        "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
        "moon": '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z"/>',
        "menu": '<path d="M4 6h16M4 12h16M4 18h16"/>',
        "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
        "play": '<path fill="currentColor" stroke="none" d="M7 4.5v15a1 1 0 0 0 1.5.86l12.5-7.5a1 1 0 0 0 0-1.72L8.5 3.64A1 1 0 0 0 7 4.5Z"/>',
        "check": '<path d="M20 6 9 17l-5-5"/>',
        "check-circle": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
        "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
        "book": '<path d="M4 4.5A2.5 2.5 0 0 1 6.5 2H20v17H6.5A2.5 2.5 0 0 0 4 21.5v-17Z"/><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>',
        "code": '<path d="m16 18 6-6-6-6M8 6l-6 6 6 6"/>',
        "notebook": '<rect x="4" y="3" width="16" height="18" rx="2"/><path d="M8 7h8M8 11h8M8 15h5"/>',
        "package": '<path d="m21 8-9-5-9 5 9 5 9-5Z"/><path d="M3 8v8l9 5 9-5V8M12 13v8"/>',
        "film": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4"/>',
        "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
        "layers": '<path d="m12 2 10 5-10 5L2 7l10-5Z"/><path d="m2 12 10 5 10-5M2 17l10 5 10-5"/>',
        "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z"/><path d="m9 12 2 2 4-4"/>',
        "colab": '<circle cx="8" cy="12" r="5"/><circle cx="16" cy="12" r="5"/>',
        "builder": '<circle cx="8" cy="7.5" r="3.2"/><path d="M2.5 20c0-3.4 2.5-5.6 5.5-5.6s5.5 2.2 5.5 5.6"/><path d="m17.2 8-2.3 2.8 2.3 2.8M20.3 8l2.3 2.8-2.3 2.8"/>',
        "external": '<path d="M14 4h6v6M20 4 10 14M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
    }
    return (f'<svg class="{cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths[name]}</svg>')


# ---------------------------------------------------------------- layout
NAV = [
    ("films", "manim-torch/index.html", "manim-torch"),
    ("ml", "machine-learning.html", "ML-manim"),
    ("dl", "deep-learning.html", "DL-manim"),
    ("gallery", "gallery/index.html", "Gallery"),
    ("foundations", "foundations.html", "Foundations"),
    ("concepts", "concepts/index.html", "Concepts"),
    ("labs", "labs.html", "Labs"),
    ("docs", "docs/index.html", "Docs"),
    ("about", "about.html", "About"),
]


PAGES = []  # (path, title, description, og image, lastmod, priority) for the sitemap and llms.txt
INDEXNOW_KEY = "6f1d3c9a8e2b47d5a0c4b8e9f2d7a613"  # also served as /<key>.txt


def clip(text, n=158):
    text = " ".join(text.replace("`", "").split())
    return text if len(text) <= n else text[: n - 4].rsplit(" ", 1)[0].rstrip(",;:.") + "..."


def ld_json(*objs):
    objs = [o for o in objs if o]
    if not objs:
        return ""
    data = {"@context": "https://schema.org", "@graph": objs}
    return '<script type="application/ld+json">' + json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") + "</script>\n"


def crumbs_ld(path, trail):
    """trail: list of (name, path) from the root to this page."""
    return {"@type": "BreadcrumbList", "@id": SITE + path + "#breadcrumb",
            "itemListElement": [{"@type": "ListItem", "position": i + 1, "name": n, "item": SITE + p}
                                for i, (n, p) in enumerate([("DeepManim", "")] + trail)]}


def page(rel, title, desc, body, current="", head="", scripts="", absolute=False, path=None,
         og="og/home.jpg", og_type="website", ld=(), robots="index, follow, max-image-preview:large, max-snippet:-1, max-video-preview:-1",
         lastmod=None, priority="0.5", sitemap=True):
    """Wrap a page body in the site layout. rel is the path back to the site root."""
    r = "/" if absolute else rel
    desc = clip(desc)
    canonical = SITE + (path or "")
    og_url = SITE + "assets/" + og
    if path is not None and sitemap:
        PAGES.append((path, title, desc, og_url, lastmod or BUILD_DATE, priority))
    seo = ((f'<link rel="canonical" href="{canonical}">\n' if not robots.startswith("noindex") else "") +
           f'<meta name="robots" content="{robots}">\n'
           f'<meta name="author" content="Mohammed Fahd">\n'
           f'<meta property="og:url" content="{canonical}">\n'
           f'<meta property="og:locale" content="en_US">\n'
           f'<meta property="og:image:width" content="1200">\n<meta property="og:image:height" content="630">\n'
           f'<meta property="og:image:alt" content="{esc(title)}">\n'
           f'<meta name="twitter:title" content="{{TWT}}">\n<meta name="twitter:description" content="{esc(desc)}">\n'
           f'<meta name="twitter:image" content="{og_url}">\n<meta name="twitter:image:alt" content="{esc(title)}">\n'
           f'<link rel="alternate" type="application/atom+xml" title="DeepManim: new films" href="{SITE}feed.xml">\n'
           f'<link rel="manifest" href="{r}site.webmanifest">\n'
           f'<meta name="application-name" content="DeepManim">\n<meta name="apple-mobile-web-app-title" content="DeepManim">\n'
           f'<meta name="color-scheme" content="dark light">\n'
           + ld_json(*ld))
    head = seo + head
    nav = "".join(
        f'<a href="{r}{href}"{" class=\"pkg\"" if key in ("films", "ml", "dl") else ""}{" aria-current=\"page\"" if key == current else ""}>{label}</a>'
        for key, href, label in NAV)
    full_title = title if title.startswith("DeepManim") else f"{title} | DeepManim"
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(full_title)}</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="{esc(full_title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="{og_type}">
<meta property="og:site_name" content="DeepManim">
<meta property="og:image" content="{og_url}">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#0F1117">
<link rel="icon" href="{r}assets/img/deepmanim-favicon.svg" type="image/svg+xml">
<link rel="icon" href="{r}assets/img/favicon.ico" sizes="48x48">
<link rel="apple-touch-icon" href="{r}assets/img/apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{r}assets/css/deepmanim.css{V}">
<link rel="stylesheet" href="{r}assets/css/site.css{V}">
{head.replace("{TWT}", esc(full_title))}<script>try{{if(localStorage.getItem('dm-theme')==='light')document.documentElement.dataset.theme='light';}}catch(e){{}}</script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="site-header">
  <div class="wrap header-inner">
    <a class="brand" href="{r}index.html" aria-label="DeepManim home">
      <img class="logo-dark" src="{r}assets/img/deepmanim-logo-horizontal-dark.svg" alt="DeepManim" width="160" height="34">
      <img class="logo-light" src="{r}assets/img/deepmanim-logo-horizontal-light.svg" alt="" width="160" height="34">
    </a>
    <nav class="site-nav" id="site-nav" aria-label="Main">{nav}</nav>
    <div class="header-tools">
      <a class="icon-btn" href="{GH}" aria-label="manim-torch on GitHub" data-tip="manim-torch on GitHub">{icon("github")}</a>
      <a class="icon-btn" href="{PKG['pypi']}" target="_blank" rel="noopener" aria-label="manim-torch on PyPI" data-tip="manim-torch on PyPI"><img class="pypi-logo" src="{r}assets/img/pypi-logo.svg" alt="" width="22" height="20"></a>
      <a class="icon-btn builder-btn" href="{BUILDER}" target="_blank" rel="noopener author" aria-label="Meet the website builder, Mohammed Fahd Abrah" data-tip="Meet the website builder"><img src="{r}assets/img/mohammed-fahd-abrah.webp" alt="" width="30" height="30" decoding="async"></a>
      <button class="icon-btn theme-toggle" type="button" aria-label="Switch between dark and light theme" data-tip="Dark or light">{icon("moon", "moon")}{icon("sun", "sun")}</button>
      <button class="icon-btn nav-toggle" type="button" aria-label="Open menu" aria-controls="site-nav" aria-expanded="false">{icon("menu")}</button>
    </div>
  </div>
</header>
<main id="main">
{body}
</main>
<footer class="site-footer">
  <div class="wrap">
    <div class="footer-grid">
      <div class="footer-brand">
        <img class="logo-dark" src="{r}assets/img/deepmanim-logo-horizontal-dark.svg" alt="DeepManim" width="170" height="36">
        <img class="logo-light" src="{r}assets/img/deepmanim-logo-horizontal-light.svg" alt="" width="170" height="36">
        <p>The film library of manim-torch: the mathematics inside PyTorch, animated from real PyTorch runs.</p>
        <div class="install"><span class="prompt">$</span><code>pip install manim-torch</code><button class="copy-btn" type="button" data-copy="pip install manim-torch">Copy</button></div>
      </div>
      <div><h4>Galleries</h4><ul>
        <li><a href="{r}manim-torch/index.html">manim-torch films</a></li>
        <li><a href="{r}machine-learning.html">ML-manim</a></li>
        <li><a href="{r}deep-learning.html">DL-manim</a></li>
        <li><a href="{r}foundations.html">Foundations</a></li>
        <li><a href="{r}gallery/index.html">Video gallery</a></li></ul></div>
      <div><h4>Learn</h4><ul>
        <li><a href="{r}concepts/index.html">All 196 concepts</a></li>
        <li><a href="{r}curriculum.html">Curriculum</a></li>
        <li><a href="{r}labs.html">Interactive labs</a></li>
        <li><a href="{r}about.html">About the project</a></li></ul></div>
      <div><h4>Library</h4><ul>
        <li><a href="{r}docs/index.html">Getting started</a></li>
        <li><a href="{r}docs/api.html">API reference</a></li>
        <li><a href="{r}docs/adding-a-film.html">Adding a film</a></li>
        <li><a href="{r}docs/changelog.html">Changelog</a></li></ul></div>
      <div><h4>Project</h4><ul>
        <li><a href="{GH}">GitHub</a></li>
        <li><a href="{PKG['pypi']}">PyPI</a></li>
        <li><a href="{GH}/discussions">Discussions</a></li>
        <li><a href="{GH}/labels/good%20first%20issue">Good first issues</a></li></ul></div>
    </div>
    <a class="builder-card" href="{BUILDER}" target="_blank" rel="noopener author">
      <span class="builder-card__icon"><img src="{r}assets/img/mohammed-fahd-abrah.webp" alt="Mohammed Fahd Abrah" width="64" height="64" loading="lazy" decoding="async"></span>
      <span class="builder-card__text"><span class="builder-card__label">Website built by</span><strong>Mohammed Fahd Abrah</strong><span>AI Engineer and Web Developer · Founder, Programming Ocean Academy</span></span>
      <span class="builder-card__go">Meet the builder {icon("arrow")}</span>
    </a>
    <div class="footer-bottom"><span>manim-torch {PKG['version']} · MIT licence · created by Mohammed Fahd</span><span>deepmanim.org</span></div>
  </div>
</footer>
<script src="{r}assets/js/site.js{V}" defer></script>
{scripts}</body>
</html>
"""


def write(path, text):
    p = OUT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


# ---------------------------------------------------------------- structured data entities
AUTHOR = {"@type": "Person", "@id": SITE + "#author", "name": "Mohammed Fahd Abrah", "alternateName": "Mohammed Fahd",
          "url": BUILDER, "jobTitle": "AI Engineer and Web Developer", "image": SITE + "assets/img/mohammed-fahd-abrah.png",
          "worksFor": {"@type": "Organization", "name": "Programming Ocean Academy", "url": "https://programming-ocean.com/"},
          "sameAs": [BUILDER, "https://github.com/MOHAMMEDFAHD"]}
ORG = {"@type": "Organization", "@id": SITE + "#org", "name": "DeepManim", "url": SITE,
       "logo": {"@type": "ImageObject", "url": SITE + "assets/img/deepmanim-icon-512.png", "width": 512, "height": 512},
       "founder": {"@id": SITE + "#author"}, "sameAs": [GH, PKG["pypi"]]}
WEBSITE = {"@type": "WebSite", "@id": SITE + "#website", "name": "DeepManim", "alternateName": "DeepManim: manim-torch films",
           "url": SITE, "inLanguage": "en", "publisher": {"@id": SITE + "#org"},
           "description": "Animated films of the mathematics inside PyTorch, made with the open-source manim-torch library.",
           "potentialAction": {"@type": "SearchAction",
                               "target": {"@type": "EntryPoint", "urlTemplate": SITE + "manim-torch/index.html?status=all&q={search_term_string}"},
                               "query-input": "required name=search_term_string"}}
SOFTWARE = {"@type": "SoftwareSourceCode", "@id": SITE + "#manim-torch", "name": "manim-torch",
            "description": "A Manim Community plugin that animates what PyTorch does inside: tensor memory and views, broadcasting, linear maps and autograd. Every number on screen comes from PyTorch.",
            "codeRepository": GH, "url": PKG["pypi"], "programmingLanguage": {"@type": "ComputerLanguage", "name": "Python"},
            "runtimePlatform": "Python 3.11 to 3.13", "version": PKG["version"], "license": "https://opensource.org/licenses/MIT",
            "author": {"@id": SITE + "#author"}, "publisher": {"@id": SITE + "#org"}, "dateModified": PKG["released"],
            "keywords": "PyTorch, Manim, autograd, tensors, linear algebra, deep learning, visualization, education",
            "targetProduct": {"@type": "SoftwareApplication", "name": "manim-torch", "operatingSystem": "Windows, macOS, Linux",
                              "applicationCategory": "DeveloperApplication", "softwareVersion": PKG["version"],
                              "downloadUrl": PKG["pypi"], "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}}}
WEBPAGE = lambda path, name, desc, kind="WebPage": {k: v for k, v in {"@type": kind, "@id": SITE + path + "#page", "url": SITE + path, "name": name,
                                                   "description": clip(desc), "isPartOf": {"@id": SITE + "#website"}, "inLanguage": "en",
                                                   "breadcrumb": {"@id": SITE + path + "#breadcrumb"} if path else None}.items() if v is not None}


def item_list(path, items):
    return {"@type": "ItemList", "@id": SITE + path + "#list", "numberOfItems": len(items),
            "itemListElement": [{"@type": "ListItem", "position": i + 1, "name": (c["film"]["title"] if c["film"] else c["title"]),
                                 "url": SITE + (f"manim-torch/{c['film']['page']}.html" if c["film"] else f"concepts/{c['slug']}.html")}
                                for i, c in enumerate(items)]}


def learning_ld(path, c, name, desc, image):
    f = c["film"]
    obj = {"@type": "LearningResource", "@id": SITE + path + "#resource", "name": name, "description": clip(desc, 300),
           "url": SITE + path, "image": image, "inLanguage": "en", "isAccessibleForFree": True,
           "learningResourceType": "Animated film" if f else "Encyclopedia entry",
           "educationalLevel": c["difficulty"], "teaches": c["title"],
           "about": {"@type": "DefinedTerm", "name": c["title"], "termCode": c["id"], "description": clip(c["lead"] or c["relation"], 300),
                     "inDefinedTermSet": {"@type": "DefinedTermSet", "name": "DeepManim encyclopedia of the mathematics inside PyTorch", "url": SITE + "concepts/index.html"}},
           "keywords": ", ".join([c["id"], c["domain_name"], "PyTorch", "Manim", TRACKS[c["track"]]["name"]]),
           "author": {"@id": SITE + "#author"}, "publisher": {"@id": SITE + "#org"}, "isPartOf": {"@id": SITE + "#website"}}
    if f:
        obj["associatedMedia"] = {"@type": "ImageObject", "contentUrl": SITE + f["preview"], "thumbnailUrl": SITE + f["poster"],
                                  "encodingFormat": "image/gif", "name": f"{c['id']} {f['title']}: animated preview"}
        obj["isBasedOn"] = {"@type": "SoftwareSourceCode", "name": f"gallery/{f['file']}.py", "codeRepository": GH, "url": f["source"],
                            "programmingLanguage": "Python", "isPartOf": {"@id": SITE + "#manim-torch"}}
        obj["hasPart"] = {"@type": "LearningResource", "name": f"{c['id']} notebook", "url": f["colab"], "learningResourceType": "Jupyter notebook"}
        if f.get("video"):
            obj["video"] = {"@type": "VideoObject", "name": f"{c['id']} {f['title']}", "description": clip(f["summary"], 300),
                            "thumbnailUrl": SITE + f["poster"], "contentUrl": SITE + f["video"], "uploadDate": BUILD_DATE}
    return obj

_dom = [DOMAINS[d]["name"].lower() for d in DOMAINS if any(c["domain"] == d for c in FILMS)]
RELEASED_DOMAINS = (", ".join(_dom[:-1]) + " and " + _dom[-1]) if len(_dom) > 1 else (_dom[0] if _dom else "the foundations")
FAQ = [
    ("What is manim-torch?", "manim-torch is an open-source Manim Community plugin that animates what happens inside PyTorch: how a tensor sits in memory, views and strides, broadcasting, linear maps and autograd. DeepManim is its film library."),
    ("Is manim-torch free?", "Yes. manim-torch is free and open source under the MIT licence. The source is on GitHub and the package is on PyPI."),
    ("How do I install manim-torch?", "Run pip install manim-torch with Python 3.11 to 3.13. It installs PyTorch and Manim Community if you do not have them. Manim also needs the system libraries Cairo, Pango and FFmpeg."),
    ("Do I need a GPU?", "No. The films render on a CPU, and the CPU-only build of PyTorch is enough: pip install torch --index-url https://download.pytorch.org/whl/cpu."),
    ("Where do the numbers in the films come from?", "Every number on screen is computed by PyTorch when the film renders. The only change on the way to the screen is rounding, done in one function, manim_torch.core.format.fmt."),
    ("Can I change a film's inputs and try it myself?", "Yes. Every released film has a Colab notebook where you check the same ideas with real PyTorch and draw your own version."),
    ("Which topics do the films cover?", "The encyclopedia maps 196 concepts in 13 domains, from tensors, linear algebra and differentiation to probability, optimization, network layers, convolution, sequences, attention and distributed systems. Released films cover " + RELEASED_DOMAINS + ", and new films are added over time."),
    ("How can I contribute a film?", "Pick an issue labelled film or good first issue on GitHub, read the film standard and the adding-a-film guide, and open a pull request."),
]


def faq_ld():
    return {"@type": "FAQPage", "@id": SITE + "#faq", "mainEntity": [
        {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": a}} for q, a in FAQ]}


def faq_html():
    items = "".join(f"<details><summary>{esc(q)}</summary><p>{esc(a)}</p></details>" for q, a in FAQ)
    return f'''<section class="section"><div class="wrap wrap--narrow" style="margin:0 auto">
  <div class="section-head"><div><span class="dm-eyebrow">Questions</span><h2>Frequently asked questions</h2></div></div>
  <div class="faq">{items}</div></div></section>'''


def share_bar(url, text):
    from urllib.parse import quote
    url = clean_url(url)
    u, t = quote(url, safe=""), quote(text, safe="")
    links = [("X", f"https://twitter.com/intent/tweet?text={t}&url={u}"),
             ("LinkedIn", f"https://www.linkedin.com/sharing/share-offsite/?url={u}"),
             ("Reddit", f"https://www.reddit.com/submit?url={u}&title={t}"),
             ("Hacker News", f"https://news.ycombinator.com/submitlink?u={u}&t={t}"),
             ("Facebook", f"https://www.facebook.com/sharer/sharer.php?u={u}"),
             ("WhatsApp", f"https://wa.me/?text={t}%20{u}"),
             ("Telegram", f"https://t.me/share/url?url={u}&text={t}")]
    a = "".join(f'<a class="share-link" href="{h}" target="_blank" rel="noopener">{n}</a>' for n, h in links)
    return (f'<div class="share" aria-label="Share this film"><span class="share-label">Share</span>{a}'
            f'<button class="share-link" type="button" data-copy="{url}">Copy link</button></div>')


# ---------------------------------------------------------------- pieces
def film_href(c, rel):
    return f'{rel}manim-torch/{c["film"]["page"]}.html' if c["film"] else f'{rel}concepts/{c["slug"]}.html'


def level_class(d):
    return {"Beginner": "dm-level--beginner", "Intermediate": "dm-level--intermediate"}.get(d, "dm-level--advanced")


def card(c, rel, lazy=True, order=0):
    f = c["film"]
    title = f["title"] if f else c["title"]
    text = f["summary"] if f else (c["lead"] or c["relation"])
    track = TRACKS[c["track"]]["short"]
    search = " ".join([c["id"], title, c["title"], c["domain_name"], track, c["search"], text]).lower()
    attrs = (f'data-id="{c["id"]}" data-track="{c["track"]}" data-domain="{c["domain"]}" '
             f'data-status="{c["status"]}" data-difficulty="{c["difficulty"]}" data-order="{order}" '
             f'data-title="{esc(title.lower())}" data-text="{esc(search)}"')
    load = ' loading="lazy" decoding="async"' if lazy else ""
    if f:
        thumb = (f'<div class="film-thumb"><img src="{rel}{f["poster"]}" data-gif="{rel}{f["preview"]}" '
                 f'alt="{esc(c["id"])} {esc(title)}: film poster" width="960" height="540"{load}>'
                 f'<span class="cid-tag">{c["id"]}</span><span class="live">Preview</span>'
                 f'<span class="play">{icon("play")}</span></div>')
        status_badge = '<span class="dm-badge dm-badge--accent">Film</span>'
    else:
        label = "Entry written" if c["status"] == "written" else "In production"
        thumb = (f'<div class="film-thumb film-thumb--planned"><span class="cid-tag">{c["id"]}</span>'
                 f'<span class="rel">{esc(c["relation"])}</span>'
                 f'<span class="soon{" written" if c["status"] == "written" else ""}">{label}</span></div>')
        status_badge = ""
    return (f'<li class="film-card" {attrs}>{thumb}<div class="film-body">'
            f'<h3>{esc(title)}</h3><p>{rich(text)}</p>'
            f'<div class="film-tags">{status_badge}<span class="dm-badge dm-badge--primary">{esc(c["domain_name"])}</span>'
            f'<span class="dm-badge {level_class(c["difficulty"])}">{c["difficulty"]}</span></div></div>'
            f'<a class="cover-link" href="{film_href(c, rel)}" aria-label="{c["id"]} {esc(title)}"></a></li>')


def gallery(rel, items, track=None, default_status="released"):
    """The filterable film gallery. All cards are in the HTML; gallery.js filters and pages them."""
    counts = {s: sum(1 for c in items if c["status"] == s) for s in ("released", "written", "planned")}
    total = len(items)
    doms = [d for d in DOMAINS if any(c["domain"] == d for c in items)]
    dom_opts = "".join(f'<option value="{d}">{d} · {esc(DOMAINS[d]["name"])}</option>' for d in doms)
    track_seg = ""
    if not track:
        track_seg = ('<div class="seg" role="group" aria-label="Gallery" data-filter="track">'
                     f'<button type="button" data-value="" aria-pressed="true">All</button>'
                     + "".join(f'<button type="button" data-value="{k}" aria-pressed="false">{esc(v["short"])}</button>'
                               for k, v in TRACKS.items()) + '</div>')
    status_seg = ('<div class="seg" role="group" aria-label="Status" data-filter="status">'
                  f'<button type="button" data-value="released" aria-pressed="false">Films<span class="n">{counts["released"]}</span></button>'
                  f'<button type="button" data-value="upcoming" aria-pressed="false">In production<span class="n">{counts["written"] + counts["planned"]}</span></button>'
                  f'<button type="button" data-value="" aria-pressed="false">Everything<span class="n">{total}</span></button></div>')
    cards = "".join(card(c, rel, order=i) for i, c in enumerate(items))
    return f"""
<section class="gallery-tools" aria-label="Filter the films">
  <div class="wrap tools-row">
    <label class="search"><span class="dm-sr-only">Search films</span>{icon("search")}<input class="dm-input" type="search" data-filter="q" placeholder="Search films, concepts or PyTorch APIs" autocomplete="off"></label>
    {track_seg}{status_seg}
    <select class="dm-select" data-filter="domain" aria-label="Domain"><option value="">All domains</option>{dom_opts}</select>
    <select class="dm-select" data-filter="difficulty" aria-label="Difficulty"><option value="">Any level</option><option>Beginner</option><option>Intermediate</option><option>Advanced</option><option>Expert</option></select>
    <select class="dm-select" data-filter="sort" aria-label="Sort"><option value="order">Encyclopedia order</option><option value="title">Title A to Z</option><option value="films">Films first</option></select>
  </div>
</section>
<section class="wrap" data-gallery data-default-status="{default_status}"{f' data-track-lock="{track}"' if track else ""}>
  <div class="result-line"><span data-result aria-live="polite">{total} items</span><button type="button" data-reset hidden>Clear filters</button></div>
  <ul class="film-grid" data-grid>{cards}</ul>
  <p class="empty-state" data-empty hidden>No film matches these filters yet. Try another search, or switch to <b>Everything</b> to see the films in production.</p>
  <div class="load-more"><button class="btn" type="button" data-more hidden>Show more films</button></div>
</section>"""


def scene_frame(rel, f, cid, title, *, autoplay=False, caption=True, player=False):
    if f.get("video"):
        media = (f'<video controls controlslist="nodownload" oncontextmenu="return false" preload="none" poster="{rel}{f["poster"]}" playsinline>'
                 f'<source src="{rel}{f["video"]}" type="video/mp4">'
                 + (f'<track kind="captions" src="{rel}{f["captions"]}" srclang="en" label="English">' if f.get("captions") else "")
                 + '</video>')
    elif autoplay:
        media = f'<img src="{rel}{f["preview"]}" alt="{esc(cid)} {esc(title)}: animated preview" width="480" height="270" fetchpriority="high">'
    else:
        media = (f'<img src="{rel}{f["poster"]}" data-gif="{rel}{f["preview"]}" alt="{esc(cid)} {esc(title)}" width="960" height="540">'
                 f'<button class="poster-btn" type="button" aria-label="Play the preview of {esc(title)}"><span>{icon("play")}</span></button>')
    cap = ""
    if caption:
        cap = (f'<figcaption class="scene-cap"><span><span class="cid">{cid}</span> <strong>{esc(title)}</strong></span>'
               f'<span class="mono">{f["scene"]}</span></figcaption>')
    return (f'<figure class="scene{" player" if player else ""}"><div class="scene-bar"><span class="scene-dots"><i></i><i></i><i></i></span>'
            f'<span class="grow">gallery/{f["file"]}.py</span><a href="{f["source"]}">source</a></div>'
            f'<div class="scene-media">{media}</div>{cap}</figure>')


# ---------------------------------------------------------------- home
def track_stats(key):
    items = [c for c in ITEMS if c["track"] == key]
    return items, sum(1 for c in items if c["film"])


TRACK_TEXT = {
    "foundations": ("01", "Tensors, linear algebra, calculus and autograd, and spectral methods: the mathematics every model is built on."),
    "ml": ("02", "Probability, information theory, numerics and optimization: how models measure error, stay stable and learn."),
    "dl": ("03", "Layers, convolution, sequences, attention and systems: the machinery of modern deep networks, from nn.Linear to FSDP."),
}


def track_card(rel, key):
    items, released = track_stats(key)
    num, text = TRACK_TEXT[key]
    films = [c for c in items if c["film"]]
    if films:
        pick = BY_ID.get("D.10") if key == "foundations" else films[0]
        media = f'<img src="{rel}{pick["film"]["poster"]}" alt="" loading="lazy" width="960" height="540">'
    else:
        rels = [c["relation"] for c in items if c["relation"]][:9]
        media = '<div class="mosaic" aria-hidden="true">' + "".join(f"<span>{esc(x)}</span>" for x in rels) + "</div>"
    pct = max(2, round(100 * released / len(items)))
    chips = "".join(f'<span class="domain-chip">{d} {esc(DOMAINS[d]["name"])}</span>' for d in TRACKS[key]["domains"])
    status = f"<b>{released}</b> films · {len(items)} concepts" if released else f"<b>{len(items)}</b> concepts in production"
    return f"""<a class="track-card" href="{rel}{TRACK_PAGES[key]}">
  <div class="track-card__media">{media}</div>
  <div class="track-card__body">
    <span class="track-num">Gallery {num}</span>
    <h3>{esc(TRACKS[key]["name"])}</h3>
    <p>{text}</p>
    <div class="domain-chips">{chips}</div>
    <div class="track-meter" title="{released} of {len(items)} concepts have a film"><i style="width:{pct}%"></i></div>
    <div class="track-card__meta"><span>{status}</span><span class="track-card__go">Open gallery {icon("arrow")}</span></div>
  </div>
</a>"""


COMPONENTS = [
    ("TensorGrid", "A tensor of rank 0 to 3 as a grid of cells, rank 4 and up as a row of slices."),
    ("MemoryRibbon", "The 1-D storage behind a tensor, with an address pointer."),
    ("ViewLink", "One wire from each cell of a view to its storage cell: views made visible."),
    ("ShapeBadge", "Live shape, strides, dtype and contiguity of a tensor."),
    ("BracketMatrix", "A matrix between square brackets, every number written by fmt."),
    ("CompGraph", "A recorded autograd graph with forward and backward tokens."),
    ("MLPDiagram", "A small network with its weights, activations and gradients."),
    ("TorchLinearMapScene", "A scene that moves the plane with a torch matrix, eigenvectors included."),
    ("CodePanel", "Code that really runs, with its output, focused line by line."),
    ("TextAxes", "Axes and plots with plain-text labels, so films render without LaTeX."),
]

EXAMPLE = '''import torch
from manim import DOWN, UP, Create, Scene

from manim_torch import MemoryRibbon, ShapeBadge, TensorGrid, ViewLink


class TransposeIsAView(Scene):
    def construct(self):
        x = torch.arange(6).reshape(2, 3)
        grid = TensorGrid(x.T).shift(UP * 1.2)  # the transpose, 3 x 2
        ribbon = MemoryRibbon(x).shift(DOWN * 1.8)  # shared memory
        badge = ShapeBadge(x.T).to_edge(UP)  # shape, strides, offset
        self.add(grid, ribbon, badge)
        self.play(Create(ViewLink(grid, ribbon)))  # one wire each'''


def highlight_py(code):
    """Small Python highlighter using the site's token classes (Pygments, Prism-compatible names)."""
    from pygments import lex
    from pygments.lexers import PythonLexer
    from pygments.token import Token
    out = []
    for tok, val in lex(code, PythonLexer()):
        v = esc(val)
        if tok in Token.Comment:
            cls = "comment"
        elif tok in Token.Keyword:
            cls = "keyword"
        elif tok in Token.Name.Function or tok in Token.Name.Class:
            cls = "function" if tok in Token.Name.Function else "class-name"
        elif tok in Token.Name.Builtin:
            cls = "builtin"
        elif tok in Token.Literal.String:
            cls = "string"
        elif tok in Token.Literal.Number:
            cls = "number"
        elif tok in Token.Operator:
            cls = "operator"
        elif tok in Token.Punctuation:
            cls = "punctuation"
        elif tok in Token.Name.Decorator:
            cls = "decorator"
        else:
            cls = ""
        out.append(f'<span class="token {cls}">{v}</span>' if cls else v)
    return "".join(out).rstrip("\n")


def codeblock(code, name="", lang="python"):
    body = highlight_py(code) if lang == "python" else esc(code)
    return (f'<div class="dm-codeblock"><div class="dm-codeblock__header"><span>{esc(name or lang)}</span>'
            f'<button class="dm-codeblock__copy" type="button">Copy</button></div>'
            f'<pre><code class="language-{lang}">{body}</code></pre></div>')


def build_home():
    rel = ""
    hero_film = BY_ID["L.03"]["film"]
    latest_ids = [i for i in CHANGELOG_ORDER if i in BY_ID and BY_ID[i]["film"]][:8]
    latest = "".join(card(BY_ID[i], rel, order=n) for n, i in enumerate(latest_ids))
    comps = "".join(f'<a class="component" href="docs/api.html#{n.lower()}"><code>{n}</code><p>{esc(t)}</p></a>'
                    for n, t in COMPONENTS)
    n_films = len(FILMS)
    body = f"""
<section class="home-hero">
  <div class="wrap hero-grid">
    <div>
      <a class="release-pill" href="{PKG['pypi']}"><b>v{PKG['version']}</b> manim-torch is on PyPI {icon("arrow")}</a>
      <h1>Watch the math inside PyTorch move.</h1>
      <p class="lead">DeepManim is the film library of <strong>manim-torch</strong>, a Manim Community plugin that animates what PyTorch does inside: tensor memory, broadcasting, linear maps and autograd. Every number on screen is computed by PyTorch while the film renders.</p>
      <div class="actions">
        <a class="btn btn-primary btn-lg" href="manim-torch/index.html">{icon("film")} Browse {n_films} films</a>
        <a class="btn btn-lg" href="docs/index.html">{icon("book")} Read the docs</a>
      </div>
      <div class="actions"><div class="install"><span class="prompt">$</span><code>pip install manim-torch</code><button class="copy-btn" type="button" data-copy="pip install manim-torch">Copy</button></div></div>
      <div class="hero-meta"><span>{icon("check-circle")} MIT licence</span><span>{icon("check-circle")} Python 3.11 to 3.13</span><span>{icon("check-circle")} A Colab notebook for every film</span></div>
    </div>
    {scene_frame(rel, hero_film, "L.03", hero_film["title"], autoplay=True)}
  </div>
</section>

<section class="wrap">
  <div class="stats">
    <div class="stat"><b>{n_films}</b><span>films released</span></div>
    <div class="stat"><b>{len(ITEMS)}</b><span>concepts mapped</span></div>
    <div class="stat"><b>{len(DOMAINS)}</b><span>domains</span></div>
    <div class="stat"><b>3</b><span>galleries</span></div>
    <div class="stat"><b>{PKG['version']}</b><span>latest release</span></div>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head"><div><span class="dm-eyebrow">Three galleries</span><h2>From tensors to transformers</h2>
      <p>The encyclopedia maps 196 concepts across 13 domains. Each gallery grows as films are released; concepts still in production show their core relation and full encyclopedia entry.</p></div></div>
    <div class="tracks">{track_card(rel, "foundations")}{track_card(rel, "ml")}{track_card(rel, "dl")}</div>
  </div>
</section>

<section class="section band">
  <div class="wrap">
    <div class="section-head"><div><span class="dm-eyebrow">Latest films</span><h2>New in the library</h2>
      <p>Hover a film to preview it. Each one has its source, a Colab notebook and the encyclopedia entry it explains.</p></div>
      <a class="btn" href="manim-torch/index.html">See all films {icon("arrow")}</a></div>
    <ul class="film-grid">{latest}</ul>
  </div>
</section>

<section class="section">
  <div class="wrap split">
    <div>
      <span class="dm-eyebrow">Every number comes from PyTorch</span>
      <h2>Draw a tensor, not a picture of one</h2>
      <p class="lead">manim-torch mobjects are built from real tensors and autograd graphs. This scene wires <code>x.T</code> to the memory it shares with <code>x</code>: the wires show the same six numbers read in a different order, and nothing is copied.</p>
      <ul class="checklist">
        <li>{icon("check")}<span><b>Numbers come from PyTorch.</b> The only change on the way to the screen is rounding, done in one place: <code>manim_torch.core.format.fmt</code>.</span></li>
        <li>{icon("check")}<span><b>The maths lives in a pure core.</b> <code>manim_torch.core</code> never imports Manim, and every result is tested against PyTorch.</span></li>
        <li>{icon("check")}<span><b>Wrong drawings fail loudly.</b> If something can't be drawn correctly, the library raises a clear <code>ValueError</code>.</span></li>
      </ul>
      <div class="actions"><a class="btn btn-primary" href="docs/index.html">Get started {icon("arrow")}</a><a class="btn" href="docs/api.html">API reference</a></div>
    </div>
    <div>{codeblock(EXAMPLE, "example.py")}
      <div class="dm-output">$ manim -ql example.py TransposeIsAView</div>
    </div>
  </div>
</section>

<section class="section band">
  <div class="wrap">
    <div class="section-head"><div><span class="dm-eyebrow">How a film is made</span><h2>From an encyclopedia entry to a 1080p film</h2></div></div>
    <ol class="steps">
      <li><h3>Encyclopedia entry</h3><p>The mathematics, its symbols, the PyTorch API that implements it and a scene-by-scene storyboard.</p></li>
      <li><h3>Film code</h3><p>One file in <code>gallery/</code>, a Manim scene built from manim-torch mobjects and held to the film standard.</p></li>
      <li><h3>PyTorch computes</h3><p>Every value, stride and gradient is read from PyTorch, checked by the tests and saved to a trace file.</p></li>
      <li><h3>Render and notebook</h3><p>The film renders with timed captions, and a Colab notebook lets you change the inputs and draw your own version.</p></li>
    </ol>
  </div>
</section>

<section class="section">
  <div class="wrap">
    <div class="section-head"><div><span class="dm-eyebrow">The library</span><h2>Building blocks for honest animations</h2>
      <p>Mobjects and scenes that take every coordinate and value from PyTorch. Use them in your own films.</p></div>
      <a class="btn" href="docs/api.html">Full API {icon("arrow")}</a></div>
    <div class="components">{comps}</div>
  </div>
</section>

<section class="section--tight">
  <div class="wrap">
    <div class="section-head"><div><span class="dm-eyebrow">Roadmap</span><h2>Where the project stands</h2></div></div>
    <ol class="roadmap">
      <li><b>M0</b><strong>Project setup and CI</strong><span>Done</span></li>
      <li><b>M1</b><strong>The tensor core</strong><span>Layout, storage, broadcasting, reductions</span></li>
      <li><b>M2</b><strong>Tensor drawings</strong><span>T.04 and T.08 films</span></li>
      <li><b>M3</b><strong>Autograd</strong><span>The D.08 film</span></li>
      <li><b>M4</b><strong>Linear maps and a small network</strong><span>L.03, L.13, D.10</span></li>
      <li><b>M5</b><strong>Code panels and traces</strong><span>Trace files and documentation</span></li>
      <li><b>M6</b><strong>Release 0.1.0</strong><span>Done</span></li>
      <li><b>M7</b><strong>Release 0.2.0</strong><span>All 14 D films, TextAxes, BracketMatrix, CodeLines</span></li>
      <li class="next"><b>Next</b><strong>More films</strong><span>New films every week; Machine Learning and Deep Learning galleries</span></li>
    </ol>
  </div>
</section>

{faq_html()}
<section class="section">
  <div class="wrap">
    <div class="cta">
      <div><h2>Add a film to the library</h2>
        <p>Films for more of the encyclopedia's 196 concepts are the most useful help. Pick an issue labelled <em>film</em> or <em>good first issue</em>, follow the film standard, and open a pull request.</p></div>
      <div class="actions" style="margin:0"><a class="btn btn-accent btn-lg" href="docs/adding-a-film.html">Adding a film</a><a class="btn btn-lg" href="{GH}/labels/film">{icon("github")} Film issues</a></div>
    </div>
  </div>
</section>"""
    write("index.html", page(rel, "DeepManim: the mathematics inside PyTorch, animated",
                             "DeepManim is the film library of manim-torch: animated films of the mathematics inside PyTorch, from tensor memory to autograd, with every number computed by PyTorch.",
                             body, "home", scripts=f'<script src="assets/js/gallery.js{V}" defer></script>\n', path="", og="og/home.jpg",
                             ld=(ORG, AUTHOR, WEBSITE, SOFTWARE, WEBPAGE("", "DeepManim", "Animated films of the mathematics inside PyTorch."), faq_ld()),
                             priority="1.0"))


# ---------------------------------------------------------------- films + tracks
def build_films_index():
    rel = "../"
    n = len(FILMS)
    body = f"""
<section class="page-head page-head--hero"><div class="wrap">
  <span class="dm-eyebrow">The manim-torch film library</span>
  <h1>Every film, every concept</h1>
  <p class="lead">{n} films are released and {len(ITEMS) - n} more concepts are in production. Filter by gallery, domain or level, search by PyTorch API, and hover a film to preview it.</p>
  <div class="head-stats"><span><b>{n}</b>films</span><span><b>{len(ITEMS)}</b>concepts</span><span><b>{len(DOMAINS)}</b>domains</span></div>
</div></section>
{gallery(rel, ITEMS)}"""
    write("manim-torch/index.html", page(rel, "manim-torch: every film, every concept", "The manim-torch film gallery: every released film and every concept in production, searchable and filterable.",
                                   body, "films", scripts=f'<script src="{rel}assets/js/gallery.js{V}" defer></script>\n',
                                   path="manim-torch/index.html", og="og/films.jpg", priority="0.9",
                                   ld=(WEBPAGE("manim-torch/index.html", "manim-torch films", "The manim-torch film gallery.", "CollectionPage"),
                                       crumbs_ld("manim-torch/index.html", [("manim-torch", "manim-torch/index.html")]), item_list("manim-torch/index.html", FILMS))))


def old_domain_lines():
    s = (OLD / "index.html").read_text()
    return {m.group(1): m.group(2) for m in re.finditer(
        r'<span class="dom-code">([A-Z]+)</span>.*?<span class="dom-lines">(.*?)</span>', s, re.S)}


DOM_LINES = old_domain_lines()

TRACK_INTRO = {
    "foundations": ("Mathematical foundations", "The layer every other gallery builds on: how a tensor sits in memory, what a matrix does to space, and how gradients flow backwards through a graph. This is where the released films live today."),
    "ml": ("Machine learning", "Probability, information theory, numerics and optimization: the ideas behind every loss function, every stable softmax and every optimizer step. Each concept below has its equation, its PyTorch API and an animation plan; films are added as they are made."),
    "dl": ("Deep learning", "From nn.Linear and its initialization to convolution, recurrent networks, attention and distributed training. Each concept below has its equation, its PyTorch API and an animation plan; films are added as they are made."),
}


def build_track(key):
    rel = ""
    items, released = track_stats(key)
    title, intro = TRACK_INTRO[key]
    cards = []
    for d in TRACKS[key]["domains"]:
        di = [c for c in items if c["domain"] == d]
        df = sum(1 for c in di if c["film"])
        lines = DOM_LINES.get(d, "")
        cards.append(f'<li><a href="#gallery" data-domain-link="{d}"><span class="dom-code">{d}</span>'
                     f'<span class="dom-name">{esc(DOMAINS[d]["name"])}</span>'
                     f'<span class="dom-count">{df} films · {len(di)} concepts</span>'
                     f'<span class="dom-lines">{lines}</span></a></li>')
    default = "released" if released else ""
    upcoming = "" if released else ('<div class="dm-callout dm-callout--warning" style="margin-top:1.5rem;max-width:72ch"><div class="dm-callout__title">Films in production</div>'
                                    'No film in this gallery is released yet. Every concept already has its encyclopedia page, and each card below becomes a film as soon as it is rendered. '
                                    f'<a href="docs/adding-a-film.html">Help make one</a>.</div>')
    body = f"""
<section class="page-head page-head--hero"><div class="wrap">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="manim-torch/index.html">manim-torch</a><span aria-hidden="true">/</span><span>{esc(TRACKS[key]["short"])}</span></nav>
  <span class="dm-eyebrow" style="margin-top:1rem">Gallery {TRACK_TEXT[key][0]}</span>
  <h1>{esc(title)}</h1>
  <p class="lead">{intro}</p>
  <div class="head-stats"><span><b>{released}</b>films released</span><span><b>{len(items)}</b>concepts</span><span><b>{len(TRACKS[key]["domains"])}</b>domains</span></div>
  {upcoming}
  <ul class="domain-grid">{"".join(cards)}</ul>
</div></section>
<div id="gallery"></div>
{gallery(rel, items, track=key, default_status=default)}"""
    write(TRACK_PAGES[key], page(rel, f"{title} gallery", f"The {title.lower()} gallery of DeepManim: films and concepts from {', '.join(DOMAINS[d]['name'] for d in TRACKS[key]['domains'])}.",
                                 body, key, scripts=f'<script src="assets/js/gallery.js{V}" defer></script>\n',
                                 path=TRACK_PAGES[key], og=f"og/track-{key}.jpg", priority="0.9",
                                 ld=(WEBPAGE(TRACK_PAGES[key], f"{title} gallery", intro, "CollectionPage"),
                                     crumbs_ld(TRACK_PAGES[key], [("manim-torch", "manim-torch/index.html"), (TRACKS[key]["short"], TRACK_PAGES[key])]),
                                     item_list(TRACK_PAGES[key], [c for c in items if c["film"]] or items))))


def build_film_pages():
    rel = "../"
    for i, c in enumerate(FILMS):
        f = c["film"]
        prev_c = FILMS[i - 1] if i > 0 else None
        next_c = FILMS[i + 1] if i + 1 < len(FILMS) else None
        same = [x for x in FILMS if x["domain"] == c["domain"] and x is not c][:6]
        more = "".join(f'<li><a class="clink" href="{x["film"]["page"]}.html"><span class="cid">{x["id"]}</span>{esc(x["film"]["title"])}</a></li>' for x in same)
        render = (f"pip install manim-torch\ngit clone {GH}\ncd manim-torch/gallery\n"
                  f"manim -qh {f['file']}.py {f['scene']}")
        nav = '<nav class="film-nav" aria-label="More films">'
        nav += (f'<a href="{prev_c["film"]["page"]}.html"><span>Previous film</span>{prev_c["id"]} {esc(prev_c["film"]["title"])}</a>' if prev_c else "<span></span>")
        nav += (f'<a class="next" href="{next_c["film"]["page"]}.html"><span>Next film</span>{next_c["id"]} {esc(next_c["film"]["title"])}</a>' if next_c else "<span></span>")
        nav += "</nav>"
        full = VIDEO_BY_FILM.get(c["id"])
        full_btn = (f'<a class="btn btn-accent" href="../{full["page"]}">{icon("play")} Watch the full film · {full["mmss"]}</a>' if full else "")
        full_note = (f' The complete film, {full["mmss"]} long, is in the <a href="../{full["page"]}">video gallery</a>.' if full else "")
        body = f"""
<div class="wrap film-hero">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="index.html">manim-torch</a><span aria-hidden="true">/</span><a href="../{TRACK_PAGES[c['track']]}">{esc(TRACKS[c['track']]['short'])}</a><span aria-hidden="true">/</span><span>{esc(c['domain_name'])}</span></nav>
</div>
<div class="wrap film-layout">
  <article>
    {scene_frame(rel, f, c["id"], f["title"], player=True)}
    <div class="film-kicker" style="margin-top:1.4rem"><span class="dm-badge dm-badge--accent">{c['id']}</span><span class="dm-badge dm-badge--primary">{esc(c['domain_name'])}</span><span class="dm-badge {level_class(c['difficulty'])}">{c['difficulty']}</span><span class="dm-badge">since {since(c['id'])}</span></div>
    <h1 class="film-title">{esc(f['title'])}</h1>
    <p class="film-summary">{rich(f['summary'])}</p>
    {share_bar(SITE + "manim-torch/" + f["page"] + ".html", f"{c['id']} {f['title']}: the math inside PyTorch, animated")}
    <section class="film-section"><h2>The idea in one line</h2>
      <p class="lead" style="margin-bottom:1rem">{esc(c['lead'])}</p>
      <div class="relation-box">{esc(c['relation'])}</div>
      <p style="margin-top:1rem"><a href="../concepts/{c['slug']}.html">Read the full encyclopedia entry for {c['id']}: the mathematics, its symbols, the PyTorch API and the storyboard {icon("arrow")}</a></p>
    </section>
    <section class="film-section"><h2>Render it yourself</h2>
      <p>The preview above is a short GIF.{full_note} Render the full film from the repository, at 1080p with <code>-qh</code> or quickly with <code>-ql</code>:</p>
      {codeblock(render, "terminal", "bash")}
      <p class="note">Manim needs Cairo, Pango and FFmpeg. Or open the notebook in Colab and run the same ideas with real PyTorch, no setup needed.</p>
    </section>
    {nav}
  </article>
  <aside class="film-aside">
    <div class="panel"><h3>Watch and learn</h3>
      {full_btn}<a class="btn{"" if full else " btn-accent"}" href="{f['colab']}">{icon("colab")} Open in Colab</a>
      <a class="btn" href="{f['notebook']}">{icon("notebook")} Notebook on GitHub</a>
      <a class="btn" href="{f['source']}">{icon("code")} Film source</a>
      <a class="btn" href="../concepts/{c['slug']}.html">{icon("book")} Encyclopedia entry</a>
    </div>
    <div class="panel"><h3>Film facts</h3><dl class="kv">
      <dt>Concept</dt><dd>{c['id']}</dd><dt>Scene</dt><dd class="mono">{f['scene']}</dd>
      <dt>Gallery</dt><dd>{esc(TRACKS[c['track']]['short'])}</dd><dt>Domain</dt><dd>{esc(c['domain_name'])}</dd>
      <dt>Level</dt><dd>{c['difficulty']}</dd><dt>Since</dt><dd>{since(c['id'])}</dd></dl></div>
    <div class="panel"><h3>More in {esc(c['domain_name'])}</h3><ul class="side-links">{more}</ul></div>
  </aside>
</div>"""
        fpath = f"manim-torch/{f['page']}.html"
        write(fpath, page(rel, f"{f['title']}: {c['id']} film", f["summary"], body, "films", path=fpath, og=f"og/film-{f['file']}.jpg",
                          og_type="article", priority="0.8", lastmod=RELEASE_DATE[since(c['id'])],
                          ld=(WEBPAGE(fpath, f"{c['id']} {f['title']}", f["summary"]),
                              crumbs_ld(fpath, [("manim-torch", "manim-torch/index.html"), (TRACKS[c['track']]['short'], TRACK_PAGES[c['track']]), (f"{c['id']} {f['title']}", fpath)]),
                              learning_ld(fpath, c, f"{c['id']} {f['title']}", f["summary"], SITE + f"assets/og/film-{f['file']}.jpg"))))


# ---------------------------------------------------------------- long-form video gallery
# The complete films (often 6 minutes or more) are hosted outside this site, for
# example on AWS (S3 + CloudFront), and listed in site/videos.json. The site only
# links to them, so the repository and the deploy stay small. site/videos/ may hold
# small local files for them: captions (.vtt) and posters (.png, .jpg, .webp).
SITE_DIR = Path(__file__).resolve().parent
VIDEO_MANIFEST = SITE_DIR / "videos.json"
VIDEO_FILES = SITE_DIR / "videos"
VIDEO_PACKAGES = {
    "manim-torch": {"name": "manim-torch", "page": "manim-torch/index.html", "pypi": PKG["pypi"],
                    "text": "PyTorch from the inside: tensors, memory, linear algebra and autograd, every number computed by PyTorch."},
    "ml-manim": {"name": "ML-manim", "page": "machine-learning.html", "pypi": None,
                 "text": "Machine learning made visible: probability, information theory, numerics and optimization."},
    "dl-manim": {"name": "DL-manim", "page": "deep-learning.html", "pypi": None,
                 "text": "Deep learning made visible: layers, convolution, sequences, attention and training at scale."},
}
_VIDEO_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOCAL_EXT = {"captions": (".vtt",), "poster": (".png", ".jpg", ".jpeg", ".webp")}


def load_videos():
    """Read and check site/videos.json. A bad entry stops the build, so a mistake never goes live."""
    if not VIDEO_MANIFEST.exists():
        return []
    data = json.loads(VIDEO_MANIFEST.read_text())
    films = {c["id"]: c for c in FILMS}
    out, errors, seen = [], [], set()
    # base_url: where the videos live, for example a CloudFront address. Entries then
    # give src as a path below it ("manim-torch/t04-strides.mp4").
    base = (data.get("base_url") or "").strip()
    if base and not re.match(r"^https://[^\s\"'<>]+/$", base):
        errors.append("site/videos.json: base_url must be an https address ending in /")
    for n, raw in enumerate(data.get("videos", []), 1):
        v = dict(raw)
        where = f"site/videos.json, video {n} ({v.get('id', '?')})"
        if v.get("src") and not v["src"].startswith("https://"):
            if not base:
                errors.append(f"{where}: src is a path, so base_url must be set")
            v["src"] = base + v["src"].lstrip("/")
        # A long version of a released film may reuse the film's title and summary.
        c = films.get(v.get("film"))
        if c:
            v.setdefault("title", c["film"]["title"])
            v.setdefault("summary", c["film"]["summary"])
        missing = [k for k in ("id", "package", "title", "summary", "src", "duration", "published") if not v.get(k)]
        if missing:
            errors.append(f"{where}: missing {', '.join(missing)}")
            continue
        if not _VIDEO_ID.match(v["id"]):
            errors.append(f"{where}: id must be lowercase words joined by '-', like t04-strides")
        if v["id"] in seen:
            errors.append(f"{where}: id is used twice")
        seen.add(v["id"])
        if v["package"] not in VIDEO_PACKAGES:
            errors.append(f"{where}: package must be one of {', '.join(VIDEO_PACKAGES)}")
        if not re.match(r"^https://[^\s\"'<>]+\.(mp4|webm)(\?[^\s\"'<>]*)?$", v["src"]):
            errors.append(f"{where}: src must be an https address of an .mp4 or .webm file")
        if not isinstance(v["duration"], int) or v["duration"] <= 0:
            errors.append(f"{where}: duration must be the length in whole seconds, for example 372")
        if not _DATE.match(str(v["published"])):
            errors.append(f"{where}: published must be a date like 2026-12-20")
        if v.get("film") and v["film"] not in films:
            errors.append(f"{where}: film {v['film']} is not a released film")
        for key, exts in _LOCAL_EXT.items():
            val = v.get(key)
            if not val or val.startswith("https://"):
                continue
            if "/" in val or "\\" in val or not val.lower().endswith(exts) or not (VIDEO_FILES / val).is_file():
                errors.append(f"{where}: {key} must be an https address or a file name in site/videos/ ending in {' '.join(exts)}")
        if not v.get("poster") and not v.get("film"):
            errors.append(f"{where}: give a poster, or a film whose poster can be used")
        out.append(v)
    if errors:
        raise SystemExit("videos.json has problems:\n  " + "\n  ".join(errors))
    for v in out:
        c = films.get(v.get("film"))
        v["concept"] = c
        v["mmss"] = f"{v['duration'] // 60}:{v['duration'] % 60:02d}"
        v["iso"] = f"PT{v['duration'] // 60}M{v['duration'] % 60}S"
        v["page"] = f"gallery/{v['id']}.html"
        v["og"] = f"og/film-{c['film']['file']}.jpg" if c else "og/gallery.jpg"

        def local(val):
            return val if not val or val.startswith("https://") else f"assets/videos/{val}"
        v["poster_url"] = local(v.get("poster")) or c["film"]["poster"]
        v["captions_url"] = local(v.get("captions"))
        v["preview_url"] = c["film"]["preview"] if c else ""
        v["width"], v["height"] = int(v.get("width") or 1920), int(v.get("height") or 1080)
    out.sort(key=lambda v: (v["published"], v["id"]), reverse=True)
    return out


VIDEOS = load_videos()
VIDEO_BY_FILM = {v["film"]: v for v in reversed(VIDEOS) if v.get("film")}


def _abs(url):
    return url if url.startswith("https://") else SITE + url


def video_card(v, rel):
    pkg = VIDEO_PACKAGES[v["package"]]
    poster = v["poster_url"] if v["poster_url"].startswith("https://") else rel + v["poster_url"]
    gif = f' data-gif="{rel}{v["preview_url"]}"' if v["preview_url"] else ""
    tag = f'<span class="cid-tag">{v["film"]}</span>' if v.get("film") else ""
    film_badge = f'<span class="dm-badge dm-badge--accent">{v["film"]}</span>' if v.get("film") else ""
    search = " ".join([v["title"], v["summary"], pkg["name"], v.get("film") or ""]).lower()
    return (f'<li class="film-card" data-package="{v["package"]}" data-text="{esc(search)}">'
            f'<div class="film-thumb"><img src="{poster}"{gif} alt="{esc(v["title"])}: video poster" width="960" height="540" loading="lazy" decoding="async">'
            f'{tag}<span class="dur">{v["mmss"]}</span><span class="play">{icon("play")}</span></div>'
            f'<div class="film-body"><h3>{esc(v["title"])}</h3><p>{rich(v["summary"])}</p>'
            f'<div class="film-tags"><span class="dm-badge dm-badge--primary pkg-badge">{esc(pkg["name"])}</span>{film_badge}'
            f'<span class="dm-badge">{v["mmss"]}</span></div></div>'
            f'<a class="cover-link" href="{rel}{v["page"]}" aria-label="{esc(v["title"])}, {v["mmss"]}"></a></li>')


def build_video_gallery():
    rel = "../"
    total = sum(v["duration"] for v in VIDEOS)
    hours = f"{total / 3600:.1f}" if total >= 3600 else f"{round(total / 60)}"
    unit = "hours" if total >= 3600 else "minutes"
    counts = {k: sum(1 for v in VIDEOS if v["package"] == k) for k in VIDEO_PACKAGES}
    pkg_cards = []
    for k, p in VIDEO_PACKAGES.items():
        state = (f'<a href="{p["pypi"]}" target="_blank" rel="noopener">On PyPI</a>' if p["pypi"] else "In development")
        pkg_cards.append(
            f'<li class="pkg-card"><span class="pkg-card__name">{esc(p["name"])}</span>'
            f'<p>{esc(p["text"])}</p>'
            f'<div class="pkg-card__meta"><span><b>{counts[k]}</b> long {"film" if counts[k] == 1 else "films"}</span><span>{state}</span></div>'
            f'<a class="pkg-card__go" href="{rel}{p["page"]}">Open {esc(p["name"])} {icon("arrow")}</a></li>')
    seg = ('<div class="seg" role="group" aria-label="Package" data-vfilter="package">'
           f'<button type="button" data-value="" aria-pressed="true">All<span class="n">{len(VIDEOS)}</span></button>'
           + "".join(f'<button type="button" data-value="{k}" aria-pressed="false">{esc(p["name"])}<span class="n">{counts[k]}</span></button>'
                     for k, p in VIDEO_PACKAGES.items()) + "</div>")
    if VIDEOS:
        listing = f"""
<section class="gallery-tools" aria-label="Filter the videos">
  <div class="wrap tools-row">
    <label class="search"><span class="dm-sr-only">Search videos</span>{icon("search")}<input class="dm-input" type="search" data-vfilter="q" placeholder="Search the long-form films" autocomplete="off"></label>
    {seg}
  </div>
</section>
<section class="wrap" data-videos>
  <div class="result-line"><span data-result aria-live="polite">{len(VIDEOS)} videos</span></div>
  <ul class="film-grid">{"".join(video_card(v, rel) for v in VIDEOS)}</ul>
  <p class="empty-state" data-empty hidden>No video matches this search.</p>
</section>"""
    else:
        listing = f"""
<section class="wrap"><div class="dm-callout video-empty"><div class="dm-callout__title">The first long-form films are on their way</div>
  Each complete film is published here as soon as it is ready, with captions, next to its short preview in the
  <a href="{rel}manim-torch/index.html">manim-torch gallery</a>.</div></section>"""
    body = f"""
<section class="page-head page-head--hero"><div class="wrap">
  <span class="dm-eyebrow">The DeepManim video gallery</span>
  <h1>Long-form films</h1>
  <p class="lead">The complete films of manim-torch, ML-manim and DL-manim. Each one takes an idea from the first picture to the last equation, at its own pace, and every number on screen comes from a real run.</p>
  <div class="head-stats"><span><b>{len(VIDEOS)}</b>{"video" if len(VIDEOS) == 1 else "videos"}</span><span><b>{hours}</b>{unit} of film</span><span><b>{len(VIDEO_PACKAGES)}</b>packages</span></div>
  <ul class="pkg-grid">{"".join(pkg_cards)}</ul>
</div></section>
{listing}"""
    write("gallery/index.html", page(rel, "Gallery: the long-form films of DeepManim",
                                     "The complete films of manim-torch, ML-manim and DL-manim: the mathematics inside PyTorch, machine learning and deep learning, animated from start to finish.",
                                     body, "gallery", scripts=f'<script src="{rel}assets/js/videos.js{V}" defer></script>\n',
                                     path="gallery/index.html", og="og/gallery.jpg", priority="0.9",
                                     ld=(WEBPAGE("gallery/index.html", "DeepManim video gallery", "The long-form films of DeepManim.", "CollectionPage"),
                                         crumbs_ld("gallery/index.html", [("Gallery", "gallery/index.html")]),
                                         {"@type": "ItemList", "@id": SITE + "gallery/index.html#list",
                                          "itemListElement": [{"@type": "ListItem", "position": i + 1, "url": SITE + v["page"], "name": v["title"]}
                                                              for i, v in enumerate(VIDEOS)]} if VIDEOS else None)))
    for i, v in enumerate(VIDEOS):
        build_video_page(v, VIDEOS[i - 1] if i > 0 else None, VIDEOS[i + 1] if i + 1 < len(VIDEOS) else None)


def video_ld(v):
    return {"@type": "VideoObject", "@id": SITE + v["page"] + "#video", "name": v["title"], "description": clip(v["summary"], 300),
            "thumbnailUrl": [_abs(v["poster_url"])], "uploadDate": v["published"], "duration": v["iso"],
            "contentUrl": v["src"], "width": v["width"], "height": v["height"], "inLanguage": "en",
            "publisher": {"@id": SITE + "#org"}, "author": {"@id": SITE + "#author"},
            "isPartOf": {"@id": SITE + "#website"}}


def build_video_page(v, prev_v, next_v):
    rel = "../"
    pkg = VIDEO_PACKAGES[v["package"]]
    c = v["concept"]
    poster = v["poster_url"] if v["poster_url"].startswith("https://") else rel + v["poster_url"]
    cap = v["captions_url"]
    remote_caps = bool(cap) and cap.startswith("https://")
    track = (f'<track kind="captions" src="{cap if remote_caps else rel + cap}" srclang="en" label="English">' if cap else "")
    kind = "video/webm" if ".webm" in v["src"] else "video/mp4"
    player = (f'<figure class="scene player video-player"><div class="scene-bar"><span class="scene-dots"><i></i><i></i><i></i></span>'
              f'<span class="grow">{esc(pkg["name"])} · {v["mmss"]}</span></div>'
              f'<div class="scene-media"><video controls controlslist="nodownload" oncontextmenu="return false" preload="metadata" playsinline poster="{poster}"{" crossorigin=\"anonymous\"" if remote_caps else ""}>'
              f'<source src="{esc(v["src"])}" type="{kind}">{track}'
              f'Your browser cannot play this video.</video></div></figure>')
    film_links = ""
    if c:
        f = c["film"]
        film_links = (f'<section class="film-section"><h2>The film in the library</h2>'
                      f'<p>This is the complete version of {c["id"]}. Its short preview, the code that draws it and the notebook are on '
                      f'<a href="{rel}manim-torch/{f["page"]}.html">the {c["id"]} film page</a>, and the mathematics is in '
                      f'<a href="{rel}concepts/{c["slug"]}.html">the encyclopedia entry</a>.</p></section>')
    same = [x for x in VIDEOS if x["package"] == v["package"] and x is not v][:6]
    more = "".join(f'<li><a class="clink" href="{x["id"]}.html"><span class="cid">{x["mmss"]}</span>{esc(x["title"])}</a></li>' for x in same)
    nav = '<nav class="film-nav" aria-label="More videos">'
    nav += (f'<a href="{prev_v["id"]}.html"><span>Newer video</span>{esc(prev_v["title"])}</a>' if prev_v else "<span></span>")
    nav += (f'<a class="next" href="{next_v["id"]}.html"><span>Older video</span>{esc(next_v["title"])}</a>' if next_v else "<span></span>")
    nav += "</nav>"
    watch = (f'<a class="btn btn-accent" href="{rel}manim-torch/{c["film"]["page"]}.html">{icon("play")} Short preview and source</a>'
             f'<a class="btn" href="{c["film"]["colab"]}">{icon("colab")} Open in Colab</a>'
             f'<a class="btn" href="{rel}concepts/{c["slug"]}.html">{icon("book")} Encyclopedia entry</a>' if c else
             f'<a class="btn btn-accent" href="{rel}{pkg["page"]}">{icon("arrow")} Open {esc(pkg["name"])}</a>')
    body = f"""
<div class="wrap film-hero">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="index.html">Gallery</a><span aria-hidden="true">/</span><a href="index.html?package={v['package']}">{esc(pkg['name'])}</a><span aria-hidden="true">/</span><span>{esc(v['title'])}</span></nav>
</div>
<div class="wrap film-layout">
  <article>
    {player}
    <div class="film-kicker" style="margin-top:1.4rem"><span class="dm-badge dm-badge--primary">{esc(pkg['name'])}</span>{f'<span class="dm-badge dm-badge--accent">{c["id"]}</span>' if c else ""}<span class="dm-badge">{v['mmss']}</span><span class="dm-badge">{v['published']}</span></div>
    <h1 class="film-title">{esc(v['title'])}</h1>
    <p class="film-summary">{rich(v['summary'])}</p>
    {share_bar(SITE + v["page"], f"{v['title']}: the full film on DeepManim")}
    {film_links}
    {nav}
  </article>
  <aside class="film-aside">
    <div class="panel"><h3>Watch and learn</h3>{watch}</div>
    <div class="panel"><h3>Video facts</h3><dl class="kv">
      <dt>Package</dt><dd>{esc(pkg['name'])}</dd><dt>Length</dt><dd>{v['mmss']}</dd>
      <dt>Published</dt><dd>{v['published']}</dd><dt>Captions</dt><dd>{"English" if cap else "Not yet"}</dd></dl></div>
    {f'<div class="panel"><h3>More from {esc(pkg["name"])}</h3><ul class="side-links">{more}</ul></div>' if more else ""}
  </aside>
</div>"""
    head = (f'<meta property="og:video" content="{esc(v["src"])}">\n<meta property="og:video:secure_url" content="{esc(v["src"])}">\n'
            f'<meta property="og:video:type" content="{kind}">\n<meta property="og:video:width" content="{v["width"]}">\n'
            f'<meta property="og:video:height" content="{v["height"]}">\n')
    write(v["page"], page(rel, f"{v['title']} (full film)", v["summary"], body, "gallery", head=head, path=v["page"], og=v["og"],
                          og_type="video.other", priority="0.8", lastmod=v["published"],
                          ld=(WEBPAGE(v["page"], v["title"], v["summary"]),
                              crumbs_ld(v["page"], [("Gallery", "gallery/index.html"), (v["title"], v["page"])]),
                              video_ld(v))))


def copy_video_files():
    """Copy the local captions and posters named in videos.json into assets/videos/."""
    dest = OUT / "assets/videos"
    for v in VIDEOS:
        for key in ("captions", "poster"):
            val = v.get(key)
            if val and not val.startswith("https://"):
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(VIDEO_FILES / val, dest / val)


# ---------------------------------------------------------------- docs
DOCS = [
    ("Start", [("index", "Getting started"), ("films", "The film gallery")]),
    ("Guides", [("film-standard", "Film standard"), ("adding-a-film", "Adding a film"), ("contributing", "Contributing")]),
    ("Reference", [("api", "API reference"), ("trace-schema", "Trace files"), ("architecture", "Architecture")]),
    ("Project", [("decisions", "Design decisions"), ("changelog", "Changelog")]),
]
MD_LINKS = {"adding_a_film.md": "adding-a-film.html", "film_standard.md": "film-standard.html", "api.md": "api.html",
            "trace_schema.md": "trace-schema.html", "decisions.md": "decisions.html", "gallery.md": "../manim-torch/index.html",
            "index.md": "index.html", "CONTRIBUTING.md": "contributing.html", "CHANGELOG.md": "changelog.html",
            "docs/film_standard.md": "film-standard.html", "docs/adding_a_film.md": "adding-a-film.html",
            "docs/trace_schema.md": "trace-schema.html", "docs/decisions.md": "decisions.html"}


def docs_nav(current):
    out = []
    for group, links in DOCS:
        out.append(f"<h4>{group}</h4><ul>")
        for slug, label in links:
            href = {"films": "../manim-torch/index.html", "architecture": "../library.html"}.get(slug, f"{slug}.html")
            out.append(f'<li><a href="{href}"{" aria-current=\"page\"" if slug == current else ""}>{label}</a></li>')
        out.append("</ul>")
    return '<nav class="docs-nav" aria-label="Documentation">' + "".join(out) + "</nav>"


def md_to_html(text, base="docs/"):
    text = re.sub(r"```\{(eval-rst|toctree)\}.*?```", "", text, flags=re.S)

    def link(m):
        label, target = m.group(1), m.group(2)
        anchor = ""
        if "#" in target and not target.startswith("http"):
            target, anchor = target.split("#", 1)
            anchor = "#" + anchor
        if target.startswith(("http", "#", "mailto:")) or not target:
            return f"[{label}]({target}{anchor})"
        if target in MD_LINKS:
            return f"[{label}]({MD_LINKS[target]}{anchor})"
        clean = target.lstrip("./")
        if clean.startswith("_static/"):
            return f"[{label}]({GH}/blob/main/docs/{clean})"
        path = (base + clean) if not clean.startswith(("src/", "gallery/", "notebooks/", "tests/", "scripts/", ".github/", "docs/")) and base else clean
        return f"[{label}]({GH}/blob/main/{path}{anchor})"
    text = re.sub(r"(?<!\!)\[([^\]]+)\]\(([^)\s]+)\)", link, text)
    text = re.sub(r"!\[([^\]]*)\]\(_static/gallery/(\w+)\.gif\)", r"![\1](../assets/films/\2.gif)", text)
    out = markdown.markdown(text, extensions=["fenced_code", "tables", "toc", "sane_lists"],
                            extension_configs={"toc": {"permalink": "#", "permalink_class": "headerlink"}})
    out = re.sub(r'<pre><code class="language-python">(.*?)</code></pre>',
                 lambda m: f'<pre><code class="language-python">{highlight_py(html.unescape(m.group(1)))}</code></pre>', out, flags=re.S)
    return out


def doc_page(slug, title, inner, desc):
    rel = "../"
    body = f'<div class="wrap docs">{docs_nav(slug)}<article class="doc">{inner}</article></div>'
    path = f"docs/{slug}.html"
    art = {"@type": "TechArticle", "@id": SITE + path + "#article", "headline": title, "description": clip(desc), "url": SITE + path,
           "about": {"@id": SITE + "#manim-torch"}, "author": {"@id": SITE + "#author"}, "publisher": {"@id": SITE + "#org"},
           "inLanguage": "en", "dateModified": BUILD_DATE, "image": SITE + "assets/og/docs.jpg"}
    write(path, page(rel, title, desc, body, "docs", path=path, og="og/docs.jpg", og_type="article", priority="0.7",
                     ld=(WEBPAGE(path, title, desc), crumbs_ld(path, [("Docs", "docs/index.html")] + ([(title, path)] if slug != "index" else [])), art, SOFTWARE if slug in ("index", "api") else None)))


def build_docs():
    # Getting started: written for the site from the README's facts
    gs = f"""
<span class="dm-eyebrow">Documentation</span>
<h1>Getting started with manim-torch</h1>
<p class="lead">manim-torch is a Manim Community plugin that animates what happens inside PyTorch: how a tensor sits in memory, why <code>t.T</code> costs nothing, what broadcasting stretches, and where gradients go on the way back. Every number you see on screen comes from PyTorch itself when the scene renders.</p>
<div class="dm-callout dm-callout--tip" style="margin:1.5rem 0"><div class="dm-callout__title">Status: {PKG['version']}, alpha</div>The drawings work and are tested, but their options may still change between releases.</div>
<h2 id="install">Install</h2>
<p>You need Python 3.11 to 3.13.</p>
{codeblock("pip install manim-torch", "terminal", "bash")}
<p>This installs PyTorch and Manim Community too, if you don't have them. For a smaller PyTorch without GPU support, install it first:</p>
{codeblock("pip install torch --index-url https://download.pytorch.org/whl/cpu", "terminal", "bash")}
<p>Manim needs a few system libraries: Cairo, Pango and FFmpeg. See the <a href="https://docs.manim.community/en/stable/installation.html">Manim installation guide</a>. Check that Manim sees the plugin:</p>
{codeblock("manim plugins --list    # should list manim_torch", "terminal", "bash")}
<h2 id="first-scene">Your first scene</h2>
<p>Save this as <code>example.py</code>. It draws the transpose of a tensor next to the memory both share, and wires each element to its storage cell.</p>
{codeblock(EXAMPLE, "example.py")}
{codeblock("manim -ql example.py TransposeIsAView", "terminal", "bash")}
<p>The wires show <code>x.T</code> reading the same six numbers in a different order: nothing is copied. Use <code>-qh</code> for 1080p.</p>
<h2 id="films">Render a gallery film</h2>
<p>Every film on this site is one file in the <code>gallery/</code> folder of the repository. Render one from that folder:</p>
{codeblock(f"git clone {GH}\ncd manim-torch/gallery\nmanim -qh t04_strides.py StridesFilm", "terminal", "bash")}
<p>Browse them all in the <a href="../manim-torch/index.html">film gallery</a>; each film page shows its scene name, source and Colab notebook.</p>
<h2 id="rules">Three rules the code keeps</h2>
<ol><li><strong>Numbers come from PyTorch.</strong> The only change on the way to the screen is rounding, done in one place: <code>manim_torch.core.format.fmt</code>.</li>
<li><strong>The maths lives in <code>manim_torch.core</code></strong>, which never imports Manim. The drawing code only turns its results into shapes.</li>
<li><strong>If the library can't draw something correctly</strong>, it says so with a clear <code>ValueError</code> instead of drawing something wrong.</li></ol>
<h2 id="develop">Work on the library</h2>
{codeblock('python -m venv .venv\nsource .venv/bin/activate          # on Windows: .venv\\Scripts\\activate\npip install torch --index-url https://download.pytorch.org/whl/cpu\npip install -e ".[dev]"\npytest', "terminal", "bash")}
<p>Then read <a href="contributing.html">Contributing</a>, the <a href="film-standard.html">film standard</a> and <a href="adding-a-film.html">adding a film</a>.</p>
<h2 id="links">Links</h2>
<ul><li><a href="{PKG['pypi']}">manim-torch on PyPI</a></li><li><a href="{GH}">Source on GitHub</a></li><li><a href="{GH}/discussions">Questions in Discussions</a></li><li><a href="{GH}/issues">Issue tracker</a></li></ul>"""
    doc_page("index", "Getting started", gs, "Install manim-torch, render your first scene and a gallery film.")

    for slug, src, title in [("film-standard", "docs/film_standard.md", "Film standard"),
                             ("adding-a-film", "docs/adding_a_film.md", "Adding a film"),
                             ("trace-schema", "docs/trace_schema.md", "Trace files"),
                             ("decisions", "docs/decisions.md", "Design decisions"),
                             ("changelog", "CHANGELOG.md", "Changelog"),
                             ("contributing", "CONTRIBUTING.md", "Contributing")]:
        text = (REPO / src).read_text()
        base = "docs/" if src.startswith("docs/") else ""
        inner = '<span class="dm-eyebrow">Documentation</span>' + md_to_html(text, base)
        doc_page(slug, title, inner, f"manim-torch documentation: {title.lower()}.")
    build_api()


# ---------------------------------------------------------------- API reference from source (no imports)
SRC = REPO / "src"
MODULE_FILES = {}
for p in (SRC / "manim_torch").rglob("*.py"):
    mod = ".".join(p.relative_to(SRC).with_suffix("").parts)
    if mod.endswith(".__init__"):
        mod = mod[:-9]
    MODULE_FILES[mod] = p
TREES = {m: ast.parse(p.read_text()) for m, p in MODULE_FILES.items()}


def find_class(name):
    for m, t in TREES.items():
        for node in t.body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                return m, node
    raise KeyError(name)


def inline_rst(s):
    s = esc(s)
    s = re.sub(r":(?:class|func|meth|attr|mod|data|exc|obj):`~?([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"``([^`]+)``", r"<code>\1</code>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"<em>\1</em>", s)
    return s


SECTIONS = ("Args", "Arguments", "Parameters", "Returns", "Return", "Raises", "Yields", "Attributes", "Example", "Examples", "Note", "Notes", "Warning", "See Also")


def render_doc(doc):
    if not doc:
        return ""
    import textwrap
    lines = textwrap.dedent(doc).strip("\n").split("\n")
    if len(lines) > 1:
        lines = [lines[0].strip()] + textwrap.dedent("\n".join(lines[1:])).split("\n")
    out, para, i = [], [], 0

    def flush():
        if para:
            out.append("<p>" + inline_rst(" ".join(x.strip() for x in para)) + "</p>")
            para.clear()
    while i < len(lines):
        ln = lines[i]
        head = ln.strip().rstrip(":")
        if ln.strip().endswith(":") and head in SECTIONS and not ln.startswith(" "):
            flush()
            i += 1
            block = []
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i])
                i += 1
            block = textwrap.dedent("\n".join(block)).strip("\n").split("\n")
            if head.startswith("Example"):
                out.append(f'<dl class="api-fields"><dt>{head}</dt><dd><pre><code>{esc(chr(10).join(block))}</code></pre></dd></dl>')
            elif head in ("Args", "Arguments", "Parameters", "Raises", "Attributes"):
                items, cur = [], None
                for b in block:
                    m = re.match(r"^(\*{0,2}[\w.]+)(\s*\([^)]*\))?:\s*(.*)$", b) if not b.startswith(" ") else None
                    if m:
                        cur = [m.group(1) + (m.group(2) or ""), m.group(3)]
                        items.append(cur)
                    elif cur:
                        cur[1] += " " + b.strip()
                lis = "".join(f"<li><code>{esc(n)}</code> {inline_rst(d)}</li>" for n, d in items)
                out.append(f'<dl class="api-fields"><dt>{head}</dt><dd><ul>{lis}</ul></dd></dl>')
            else:
                out.append(f'<dl class="api-fields"><dt>{head}</dt><dd><p>{inline_rst(" ".join(x.strip() for x in block))}</p></dd></dl>')
            continue
        if not ln.strip():
            flush()
        elif ln.startswith(">>>"):
            flush()
            block = []
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            out.append(f"<pre><code>{esc(chr(10).join(block))}</code></pre>")
            continue
        else:
            para.append(ln)
        i += 1
    flush()
    return "".join(out)


def signature(fn, drop_self=True):
    a = fn.args
    parts = []
    posargs = a.posonlyargs + a.args
    defaults = [None] * (len(posargs) - len(a.defaults)) + list(a.defaults)
    for arg, d in zip(posargs, defaults):
        if drop_self and arg.arg in ("self", "cls"):
            continue
        s = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
        if d is not None:
            s += f" = {ast.unparse(d)}"
        parts.append(s)
    if a.vararg:
        parts.append("*" + a.vararg.arg + (f": {ast.unparse(a.vararg.annotation)}" if a.vararg.annotation else ""))
    elif a.kwonlyargs:
        parts.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        s = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
        if d is not None:
            s += f" = {ast.unparse(d)}"
        parts.append(s)
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return "(" + ", ".join(parts) + ")" + ret


def class_html(node, modname, members=None, public_name=None):
    init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    sig = signature(init) if init else "()"
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    name = public_name or f"{modname}.{node.name}"
    mlist = []
    funcs = {n.name: n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if members is None:
        members = [n for n in funcs if not n.startswith("_")]
    for m in members:
        fn = funcs.get(m)
        if not fn:
            continue
        is_prop = any(ast.unparse(d) in ("property", "cached_property", "functools.cached_property") for d in fn.decorator_list)
        sig_m = "" if is_prop else esc(signature(fn))
        kind = "property " if is_prop else ""
        ret = f" -> {esc(ast.unparse(fn.returns))}" if is_prop and fn.returns else ""
        mlist.append(f'<li id="{node.name.lower()}-{m.lower()}"><code class="msig">{kind}<b>{m}</b>{sig_m}{ret}</code>{render_doc(ast.get_docstring(fn))}</li>')
    fields = ""
    if any(isinstance(n, ast.AnnAssign) for n in node.body) and not init:  # dataclass-like
        fs = [f"<li><code>{esc(ast.unparse(n.target))}: {esc(ast.unparse(n.annotation))}{(' = ' + esc(ast.unparse(n.value))) if n.value else ''}</code></li>"
              for n in node.body if isinstance(n, ast.AnnAssign)]
        fields = f'<dl class="api-fields"><dt>Fields</dt><dd><ul>{"".join(fs)}</ul></dd></dl>'
        sig = ""
    return (f'<div class="api-item" id="{node.name.lower()}"><div class="api-sig"><span class="kind">class</span>'
            f'<span class="name">{esc(name)}</span><span class="args">{esc(sig)}</span>'
            + (f'<br><span class="args">bases: {esc(bases)}</span>' if bases else "") + "</div>"
            f'<div class="api-body">{render_doc(ast.get_docstring(node))}{fields}'
            + (f'<ul class="api-members">{"".join(mlist)}</ul>' if mlist else "") + "</div></div>")


def module_html(modname):
    tree = TREES[modname]
    allv = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in n.targets):
            allv = ast.literal_eval(n.value)
    defs = {}
    body = tree.body
    for idx, n in enumerate(body):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            defs[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            tgt = n.targets[0] if isinstance(n, ast.Assign) else n.target
            nm = getattr(tgt, "id", None)
            if nm:
                doc = None
                if idx + 1 < len(body) and isinstance(body[idx + 1], ast.Expr) and isinstance(getattr(body[idx + 1], "value", None), ast.Constant) and isinstance(body[idx + 1].value.value, str):
                    doc = body[idx + 1].value.value
                defs[nm] = (n, doc)
    names = allv if allv is not None else [k for k in defs if not k.startswith("_")]
    parts = [f'<div class="api-body" style="padding:0">{render_doc(ast.get_docstring(tree))}</div>']
    for nm in names:
        d = defs.get(nm)
        if d is None:
            continue
        if isinstance(d, ast.ClassDef):
            parts.append(class_html(d, modname))
        elif isinstance(d, ast.FunctionDef):
            parts.append(f'<div class="api-item" id="{nm.lower()}"><div class="api-sig"><span class="kind">def</span>'
                         f'<span class="name">{esc(modname)}.{nm}</span><span class="args">{esc(signature(d, False))}</span></div>'
                         f'<div class="api-body">{render_doc(ast.get_docstring(d))}</div></div>')
        else:
            n, doc = d
            val = ast.unparse(n.value) if n.value is not None else ""
            parts.append(f'<div class="api-item" id="{nm.lower()}"><div class="api-sig"><span class="kind">const</span>'
                         f'<span class="name">{esc(modname)}.{nm}</span><span class="args"> = {esc(val[:120])}</span></div>'
                         f'<div class="api-body">{render_doc(doc)}</div></div>')
    return "".join(parts)


def build_api():
    text = (REPO / "docs/api.md").read_text()
    out = ['<span class="dm-eyebrow">Reference</span><h1>API reference</h1>'
           '<p class="lead">The public API is what each module lists in <code>__all__</code>. Generated from the manim-torch source.</p>']
    toc = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        head, rest = block.split("\n", 1)
        sid = re.sub(r"[^a-z0-9]+", "-", head.lower()).strip("-")
        toc.append(f'<li><a href="#{sid}">{esc(head)}</a></li>')
        out.append(f'<h2 id="{sid}">{esc(head)}</h2>')
        prose = re.sub(r"```\{eval-rst\}.*?```", "", rest, flags=re.S).strip()
        if prose:
            out.append(markdown.markdown(prose))
        for m in re.finditer(r"\.\. (autoclass|automodule):: ([\w.]+)(?:\n\s+:members:(.*))?", rest):
            kind, target, members = m.group(1), m.group(2), (m.group(3) or "").strip()
            if kind == "autoclass":
                cname = target.split(".")[-1]
                modname, node = find_class(cname)
                mem = [x.strip() for x in members.split(",") if x.strip()] if members else []
                out.append(class_html(node, modname, mem, public_name=target))
            else:
                out.append(module_html(target))
    out.insert(1, '<details open><summary>On this page</summary><ul style="columns:2;margin:0.5rem 0 0">' + "".join(toc) + "</ul></details>")
    doc_page("api", "API reference", "".join(out), "The manim-torch API: mobjects, scenes, theme and the pure core.")


# ---------------------------------------------------------------- legacy encyclopedia pages
def rewrap(src_rel, current):
    src = (OLD / src_rel).read_text()
    depth = src_rel.count("/")
    rel = "../" * depth
    title = html.unescape(re.search(r"<title>(.*?)</title>", src, re.S).group(1)).replace(" | manim-torch", "").replace("manim-torch: ", "")
    desc = html.unescape((re.search(r'<meta name="description" content="([^"]*)"', src) or [None, ""])[1] or "")
    main = src[src.find('<main id="main">') + len('<main id="main">'): src.rfind("</main>")]
    head = '<link rel="stylesheet" href="' + rel + 'assets/katex/katex.min.css">\n' if "katex.min.css" in src else ""
    tail = src[src.rfind("</footer>"):]
    scripts = "".join(s + "\n" for s in re.findall(r"<script[^>]*src=\"[^\"]*\"[^>]*></script>", tail) if "site.js" not in s and "hero.js" not in s)
    return rel, title, desc, main, head, scripts


def film_embed(c, rel):
    f = c["film"]
    return (f'<div class="concept-film">{scene_frame(rel, f, c["id"], f["title"], player=True, caption=False)}'
            f'<div class="actions" style="margin-top:0.9rem"><a class="btn btn-primary btn-small" href="{rel}manim-torch/{f["page"]}.html">{icon("film")} Film page</a>'
            f'<a class="btn btn-accent btn-small" href="{f["colab"]}">{icon("colab")} Open in Colab</a>'
            f'<a class="btn btn-small" href="{f["source"]}">{icon("code")} Source</a></div></div>')


def build_legacy():
    replacements = {
        "library.html": [("Status: in development. Not yet released.", f"Status: {PKG['version']}, released on PyPI. Install it with <code>pip install manim-torch</code>."),
                         ("The manim-torch library", "Architecture of manim-torch")],
        "about.html": [("manim-torch is a visual encyclopedia of the mathematics inside PyTorch, and the library that animates it.",
                        "DeepManim is the home of manim-torch: a visual encyclopedia of the mathematics inside PyTorch, and the open-source library that animates it."),
                       ("The films will be drawn by manim-torch, which reads every value from PyTorch while rendering.",
                        f"The films are drawn by manim-torch, which reads every value from PyTorch while rendering. {len(FILMS)} films are released.")],
        "labs.html": [("For real PyTorch with any input you like, each pilot concept will have a Colab notebook.",
                       "For real PyTorch with any input you like, every released film has a Colab notebook.")],
    }
    pages = {"concepts/index.html": "concepts", "curriculum.html": "concepts", "labs.html": "labs",
             "library.html": "docs", "about.html": "about"}
    for p in sorted((OLD / "concepts").glob("*.html")):
        pages.setdefault(f"concepts/{p.name}", "concepts")
    for src_rel, current in pages.items():
        rel, title, desc, main, head, scripts = rewrap(src_rel, current)
        for a, b in replacements.get(src_rel, []):
            assert a in main, (src_rel, a[:40])
            main = main.replace(a, b)
        slug = Path(src_rel).stem
        c = next((x for x in ITEMS if x["slug"] == slug), None) if src_rel.startswith("concepts/") else None
        if src_rel.startswith("concepts/") and slug != "index":
            if c and c["film"]:
                main, n = re.subn(r'<div class="film-slot"[^>]*>.*?</div>', film_embed(c, rel), main, count=1, flags=re.S)
                if n == 0:  # page without a slot: put the film under the heading
                    main = main.replace("</header>", "</header>" + film_embed(c, rel), 1)
                main = re.sub(r'(<p class="concept-id">[^<]*)', r'\1 <span class="badge badge-film">Film</span>', main, count=1)
        if src_rel == "concepts/index.html":
            def mark(m):
                row = m.group(0)
                cid = re.search(r'<td class="col-id"><a href="[^"]+">([^<]+)</a>', row)
                c = BY_ID.get(cid.group(1)) if cid else None
                if c and c["film"]:
                    row = re.sub(r'data-status="[^"]+"', 'data-status="film"', row, count=1)
                    row = re.sub(r'<td class="col-status">.*?</td>', f'<td class="col-status"><a class="badge badge-film" href="../manim-torch/{c["film"]["page"]}.html">Film</a></td>', row, count=1, flags=re.S)
                return row
            main = re.sub(r'<tr data-domain="[^"]+".*?</tr>', mark, main, flags=re.S)
            main = main.replace('<option value="pilot">Pilot film</option>', '<option value="film">Film released</option><option value="pilot">Pilot film</option>')
            main = main.replace("Every mathematical idea in the encyclopedia, grouped by domain.",
                                f"Every mathematical idea in the encyclopedia, grouped by domain. {len(FILMS)} of them have a released film.")
        if src_rel == "curriculum.html":
            for c in FILMS:
                main = re.sub(rf'class="chip( chip-\w+)?"([^>]*href="concepts/{c["slug"]}\.html")', r'class="chip chip-film"\2', main)
        og, ld, prio = "og/concepts.jpg", [WEBPAGE(src_rel, title, desc)], "0.6"
        names = {"concepts/index.html": "Concepts", "curriculum.html": "Curriculum", "labs.html": "Labs", "library.html": "Architecture", "about.html": "About"}
        if src_rel.startswith("concepts/") and slug != "index" and c:
            og = f"og/concept-{slug}.jpg"
            prio = "0.7" if c["film"] or c["status"] == "written" else "0.5"
            ld += [crumbs_ld(src_rel, [("Concepts", "concepts/index.html"), (f"{c['id']} {c['title']}", src_rel)]),
                   learning_ld(src_rel, c, f"{c['id']} {c['title']}", c["lead"] or c["relation"], SITE + "assets/" + og)]
            if c["film"]:
                main = main.replace('</header>', '</header>' + share_bar(SITE + src_rel, f"{c['id']} {c['title']}: the math inside PyTorch, animated"), 1)
        else:
            ld.append(crumbs_ld(src_rel, [(names.get(src_rel, title), src_rel)]))
            if src_rel == "concepts/index.html":
                ld.append(item_list(src_rel, ITEMS))
                prio = "0.8"
            if src_rel == "about.html":
                ld += [ORG, AUTHOR]
        write(src_rel, page(rel, title, desc, main, current, head=head, scripts=scripts, path=src_rel, og=og, priority=prio,
                            og_type="article" if src_rel.startswith("concepts/") and slug != "index" else "website", ld=tuple(ld)))

    # 404 is served at any depth, so it links the root with absolute paths
    _, title, desc, main, head, _ = rewrap("404.html", "")
    write("404.html", page("", "Page not found", desc, main, "", absolute=True, robots="noindex, follow", sitemap=False))


# ---------------------------------------------------------------- data, sitemap, extras
def build_data():
    from xml.sax.saxutils import escape as xesc
    public = dict(CAT)
    public["items"] = [{k: v for k, v in c.items() if k not in ("search", "page", "entry")} for c in ITEMS]
    write("data/catalogue.json", json.dumps(public, ensure_ascii=False, separators=(",", ":")))

    # sitemap.xml with images (social card + film poster)
    poster = {f"manim-torch/{c['film']['page']}.html": c for c in FILMS}
    poster.update({f"concepts/{c['slug']}.html": c for c in FILMS})
    video_pages = {v["page"]: v for v in VIDEOS}
    rows = []
    for path, title, desc, og, lastmod, prio in sorted(PAGES, key=lambda r: (-float(r[5]), r[0])):
        imgs = [og]
        if path in poster:
            imgs.append(SITE + poster[path]["film"]["poster"])
        img_xml = "".join(f"<image:image><image:loc>{xesc(u)}</image:loc></image:image>" for u in imgs)
        v = video_pages.get(path)
        if v:
            img_xml += (f"<video:video><video:thumbnail_loc>{xesc(_abs(v['poster_url']))}</video:thumbnail_loc>"
                        f"<video:title>{xesc(v['title'])}</video:title><video:description>{xesc(clip(v['summary'], 1000))}</video:description>"
                        f"<video:content_loc>{xesc(v['src'])}</video:content_loc><video:duration>{v['duration']}</video:duration>"
                        f"<video:publication_date>{v['published']}</video:publication_date></video:video>")
        rows.append(f"  <url><loc>{xesc(SITE + path)}</loc><lastmod>{lastmod}</lastmod><priority>{prio}</priority>{img_xml}</url>")
    write("sitemap.xml", '<?xml version="1.0" encoding="UTF-8"?>\n'
          '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1" xmlns:video="http://www.google.com/schemas/sitemap-video/1.1">\n'
          + "\n".join(rows) + "\n</urlset>\n")

    # robots.txt: search engines and AI crawlers are welcome
    ai_bots = ["GPTBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot", "Claude-User", "Claude-SearchBot", "anthropic-ai",
               "PerplexityBot", "Perplexity-User", "Google-Extended", "Applebot", "Applebot-Extended", "Bingbot",
               "CCBot", "Meta-ExternalAgent", "DuckAssistBot", "cohere-ai", "MistralAI-User", "YouBot", "Amazonbot"]
    robots = ["# DeepManim (deepmanim.org): the mathematics inside PyTorch, animated.",
              "# Search engines and AI assistants are welcome to read and cite every page.",
              "# A summary for language models is at /llms.txt", "",
              "User-agent: *", "Allow: /", "Disallow: /*?q=", "Disallow: /*&q=", ""]
    for bot in ai_bots:
        robots += [f"User-agent: {bot}", "Allow: /", ""]
    robots += [f"Sitemap: {SITE}sitemap.xml", ""]
    write("robots.txt", "\n".join(robots))

    # llms.txt (llmstxt.org) and llms-full.txt
    def mdline(c):
        f = c["film"]
        return f"- [{c['id']} {f['title']}]({SITE}manim-torch/{f['page']}.html): {clip(f['summary'], 220)}"
    llms = [f"# DeepManim", "",
            f"> DeepManim (deepmanim.org) is the film library of manim-torch {PKG['version']}, an open-source (MIT) Manim Community plugin "
            "by Mohammed Fahd that animates the mathematics inside PyTorch: tensor memory and strides, views, broadcasting, linear maps, "
            "autograd and backpropagation. Every number shown in a film is computed by PyTorch when the film renders.", "",
            f"- Install: `pip install manim-torch` (Python 3.11 to 3.13; Manim needs Cairo, Pango and FFmpeg)",
            f"- Source: {GH}", f"- Package: {PKG['pypi']}",
            f"- {len(FILMS)} films are released; the encyclopedia maps {len(ITEMS)} concepts in {len(DOMAINS)} domains.",
            f"- Machine-readable catalogue of every film and concept: {SITE}data/catalogue.json", "",
            "## Getting started", "",
            f"- [Getting started]({SITE}docs/index.html): install, first scene, render a gallery film",
            f"- [API reference]({SITE}docs/api.html): TensorGrid, MemoryRibbon, ViewLink, ShapeBadge, BracketMatrix, CompGraph, MLPDiagram, TorchLinearMapScene, CodePanel, TextAxes and the pure core",
            f"- [Adding a film]({SITE}docs/adding-a-film.html) and the [film standard]({SITE}docs/film-standard.html)", "",
            "## Galleries", "",
            f"- [All films]({SITE}manim-torch/index.html)",
            f"- [Foundations]({SITE}foundations.html): tensors, linear algebra, differentiation, spectral methods",
            f"- [ML-manim]({SITE}machine-learning.html): machine learning: probability, information theory, numerics, optimization",
            f"- [DL-manim]({SITE}deep-learning.html): deep learning: network layers, convolution, sequences, attention, systems",
            f"- [Video gallery]({SITE}gallery/index.html): the complete long-form films of manim-torch, ML-manim and DL-manim", "",
            "## Films", ""] + [mdline(c) for c in FILMS] + [""] + (
            ["## Long-form videos", ""] + [f"- [{v['title']}]({SITE}{v['page']}): {v['mmss']}, {VIDEO_PACKAGES[v['package']]['name']}. {clip(v['summary'], 200)}"
                                           for v in VIDEOS] + [""] if VIDEOS else []) + [
            "## Optional", "",
            f"- [All {len(ITEMS)} concepts]({SITE}concepts/index.html)",
            f"- [Full text for language models]({SITE}llms-full.txt)",
            f"- [Changelog]({SITE}docs/changelog.html)", f"- [About]({SITE}about.html)", ""]
    write("llms.txt", "\n".join(llms))
    full = llms[:13] + ["## Frequently asked questions", ""] + [f"### {q}\n\n{a}\n" for q, a in FAQ] + ["## Films", ""]
    for c in FILMS:
        f = c["film"]
        full += [f"### {c['id']} {f['title']}", "",
                 f"- Page: {SITE}manim-torch/{f['page']}.html", f"- Encyclopedia entry: {SITE}concepts/{c['slug']}.html",
                 f"- Domain: {c['domain_name']} ({TRACKS[c['track']]['name']}), level: {c['difficulty']}",
                 f"- Core relation: {c['relation']}", f"- Scene: `{f['scene']}` in `gallery/{f['file']}.py`",
                 f"- Notebook: {f['colab']}", "", f["summary"], "", c["lead"], ""]
    full += ["## All concepts", ""]
    for d in DOMAINS:
        full += [f"### {d}: {DOMAINS[d]['name']}", ""]
        full += [f"- {c['id']} [{c['title']}]({SITE}concepts/{c['slug']}.html): {c['relation']}" + (" (film released)" if c["film"] else "")
                 for c in ITEMS if c["domain"] == d] + [""]
    write("llms-full.txt", "\n".join(full))

    # Atom feed of films
    entries = []
    for c in sorted(FILMS, key=lambda c: RELEASE_DATE[since(c["id"])], reverse=True):
        f = c["film"]
        url = f"{SITE}manim-torch/{f['page']}.html"
        entries.append(f"""  <entry>
    <title>{xesc(c['id'] + ' ' + f['title'])}</title>
    <link href="{url}"/>
    <id>{url}</id>
    <updated>{RELEASE_DATE[since(c['id'])]}T00:00:00Z</updated>
    <category term="{xesc(c['domain_name'])}"/>
    <summary>{xesc(f['summary'].replace('`', ''))}</summary>
    <content type="html">{xesc(f'<p><img src="{SITE}{f["poster"]}" alt="{c["id"]}"></p><p>' + esc(f['summary'].replace('`', '')) + '</p>')}</content>
  </entry>""")
    write("feed.xml", f"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>DeepManim: new films</title>
  <subtitle>Animated films of the mathematics inside PyTorch, made with manim-torch.</subtitle>
  <link href="{SITE}feed.xml" rel="self"/>
  <link href="{SITE}"/>
  <id>{SITE}</id>
  <updated>{BUILD_DATE}T00:00:00Z</updated>
  <author><name>Mohammed Fahd</name></author>
  <icon>{SITE}assets/img/deepmanim-icon-512.png</icon>
{chr(10).join(entries)}
</feed>
""")

    write("site.webmanifest", json.dumps({
        "name": "DeepManim", "short_name": "DeepManim",
        "description": "Animated films of the mathematics inside PyTorch.", "start_url": "./", "scope": "./",
        "display": "standalone", "background_color": "#0F1117", "theme_color": "#0F1117",
        "icons": [{"src": "assets/img/deepmanim-icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "assets/img/deepmanim-icon-512.png", "sizes": "512x512", "type": "image/png"},
                  {"src": "assets/img/deepmanim-icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}]}, indent=1))
    write(".well-known/security.txt", f"Contact: {GH}/security/advisories/new\nExpires: 2027-12-31T23:59:59Z\n"
          f"Policy: {GH}/blob/main/SECURITY.md\nPreferred-Languages: en, ar\nCanonical: {SITE}.well-known/security.txt\n")
    write("humans.txt", f"/* TEAM */\nCreator: Mohammed Fahd\nGitHub: https://github.com/MOHAMMEDFAHD\nLocation: Malaysia\n\n"
          f"/* SITE */\nProject: manim-torch {PKG['version']}\nSource: {GH}\nStandards: HTML5, CSS3, schema.org\n"
          f"Components: Manim Community, PyTorch, KaTeX\nLast update: {BUILD_DATE}\n")
    write(f"{INDEXNOW_KEY}.txt", INDEXNOW_KEY)

    ht = (OLD / ".htaccess").read_text().replace(
        "  AddType font/woff2 .woff2\n", "  AddType font/woff2 .woff2\n  AddType text/vtt .vtt\n  AddType video/mp4 .mp4\n"
        "  AddType application/manifest+json .webmanifest\n  AddType application/atom+xml .xml\n").replace(
        '  ExpiresByType image/svg+xml "access plus 30 days"\n',
        '  ExpiresByType image/svg+xml "access plus 30 days"\n  ExpiresByType image/png "access plus 30 days"\n'
        '  ExpiresByType image/jpeg "access plus 30 days"\n  ExpiresByType image/gif "access plus 30 days"\n'
        '  ExpiresByType video/mp4 "access plus 30 days"\n  ExpiresByType application/json "access plus 1 hour"\n').replace(
        "AddOutputFilterByType DEFLATE text/html text/css application/javascript application/json image/svg+xml",
        "AddOutputFilterByType DEFLATE text/html text/css text/plain text/xml application/xml application/atom+xml application/javascript application/json application/manifest+json image/svg+xml")
    ht = """# DeepManim: one canonical address, https://deepmanim.org/
<IfModule mod_rewrite.c>
  RewriteEngine On
  RewriteCond %{HTTP_HOST} ^www\\. [NC]
  RewriteRule ^ https://deepmanim.org%{REQUEST_URI} [L,R=301,NE]
  RewriteCond %{HTTPS} off
  RewriteCond %{HTTP:X-Forwarded-Proto} !https
  RewriteRule ^ https://deepmanim.org%{REQUEST_URI} [L,R=301,NE]

  # Earlier addresses: /films/... and underscore film names -> /manim-torch/<film>
""" + "".join(f"  RewriteRule ^(films|manim-torch)/{c['film']['file']}(\\.html)?/?$ https://deepmanim.org/manim-torch/{c['film']['page']} [R=301,L]\n" for c in FILMS if c['film']['file'] != c['film']['page']) + """  RewriteRule ^films/?(index\\.html)?$ https://deepmanim.org/manim-torch/ [R=301,L]
  RewriteRule ^films/(.+?)(\\.html)?/?$ https://deepmanim.org/manim-torch/$1 [R=301,L]

  # Clean addresses: no .html in any URL
  # /dir/index.html -> /dir/   and   /index.html -> /
  RewriteCond %{THE_REQUEST} \\s/+(.*/)?index\\.html[\\s?] [NC]
  RewriteRule ^ https://deepmanim.org/%1 [R=301,L,NE]
  # /page.html -> /page   (the 404 page is left alone)
  RewriteCond %{THE_REQUEST} \\s/+(.+?)\\.html[\\s?] [NC]
  RewriteCond %1 !^(404|google[0-9a-f]+)$
  RewriteRule ^ https://deepmanim.org/%1 [R=301,L,NE]
  # /page/ -> /page   when page.html exists
  RewriteCond %{REQUEST_FILENAME} !-d
  RewriteCond %{DOCUMENT_ROOT}/$1.html -f
  RewriteRule ^(.+)/$ https://deepmanim.org/$1 [R=301,L]
  # serve /page from page.html
  RewriteCond %{REQUEST_FILENAME} !-d
  RewriteCond %{REQUEST_FILENAME} !-f
  RewriteCond %{REQUEST_FILENAME}.html -f
  RewriteRule ^(.+)$ $1.html [L]
</IfModule>
AddDefaultCharset UTF-8
AddCharset UTF-8 .txt .xml .json .webmanifest .css .js
Options -Indexes
""" + ht + """
<IfModule mod_headers.c>
  Header always set X-Content-Type-Options "nosniff"
  Header always set Referrer-Policy "strict-origin-when-cross-origin"
  Header always set X-Frame-Options "SAMEORIGIN"
  Header always set Permissions-Policy "camera=(), microphone=(), geolocation=(), interest-cohort=()"
  Header always set Strict-Transport-Security "max-age=31536000"
  <FilesMatch "\\.(json|txt|xml)$">
    Header set Access-Control-Allow-Origin "*"
  </FilesMatch>
  <FilesMatch "^(404)\\.html$">
    Header set X-Robots-Tag "noindex"
  </FilesMatch>
</IfModule>
"""
    write(".htaccess", ht)


# ---------------------------------------------------------------- clean URLs (no .html in any address)
def clean_url(u):
    """https://deepmanim.org/manim-torch/index.html?x -> .../manim-torch/?x ; page.html#a -> page#a ; index.html -> ./"""
    m = re.match(r"^([^?#]*)(.*)$", u)
    path, rest = m.group(1), m.group(2)
    if path.endswith("index.html"):
        path = path[: -len("index.html")]
        if path == "":
            path = "./"
    elif path.endswith(".html") and not path.endswith("404.html"):
        path = path[: -len(".html")]
    return path + rest


def clean_site():
    """Rewrite every internal link and every deepmanim.org address in the output to its clean form."""
    attr = re.compile(r'((?:href|data-copy)=")([^"]+)(")')
    absu = re.compile(r"https://deepmanim\.org/[^\s\"'<>)\]]*")

    def fix_attr(m):
        v = m.group(2)
        if v.startswith(("http://", "mailto:", "#", "data:", "//", "javascript:")) or ".html" not in v:
            if v.startswith("https://deepmanim.org/"):
                return m.group(1) + clean_url(v) + m.group(3)
            return m.group(0)
        if "assets/" in v:
            return m.group(0)
        return m.group(1) + clean_url(v) + m.group(3)
    for f in OUT.rglob("*"):
        if f.suffix not in (".html", ".xml", ".txt", ".json", ".webmanifest") or "assets" in f.parts:
            continue
        s = f.read_text()
        if f.suffix == ".html":
            s = attr.sub(fix_attr, s)
        s = absu.sub(lambda m: clean_url(m.group(0)), s)
        f.write_text(s)


def write_indexnow():
    """URLs to announce after a deploy: the galleries and every film page (written next to public_html)."""
    urls = [SITE, SITE + "manim-torch/", SITE + "foundations", SITE + "machine-learning", SITE + "deep-learning",
            SITE + "gallery/", SITE + "llms.txt", SITE + "feed.xml"] + [f"{SITE}manim-torch/{c['film']['page']}" for c in FILMS] + [
            f"{SITE}gallery/{v['id']}" for v in VIDEOS]
    (OUT.parent / "indexnow.json").write_text(json.dumps(
        {"host": "deepmanim.org", "key": INDEXNOW_KEY, "keyLocation": f"{SITE}{INDEXNOW_KEY}.txt", "urlList": urls}, indent=1))


def copy_film_media():
    """Copy each film's poster and preview from the repo into assets/films/."""
    dest = OUT / "assets/films"
    dest.mkdir(parents=True, exist_ok=True)
    for c in FILMS:
        for ext in ("png", "gif"):
            src = REPO / "docs/_static/gallery" / f"{c['film']['file']}.{ext}"
            if src.exists():
                shutil.copy2(src, dest / src.name)
            else:
                print("missing media:", src.name)


if __name__ == "__main__":
    copy_film_media()
    build_home()
    build_films_index()
    for k in TRACKS:
        build_track(k)
    build_film_pages()
    copy_video_files()
    build_video_gallery()
    build_docs()
    build_legacy()
    build_data()
    clean_site()
    write_indexnow()
    print("pages:", sum(1 for _ in OUT.rglob("*.html")))
