"""Branded 1200x630 social images (Open Graph / X cards) for every DeepManim page.

Usage: python make_og.py <catalogue.json> <public_html>
Needs Pillow and rsvg-convert (librsvg). Fonts are read from ./fonts next to this script.
Writes public_html/assets/og/*.jpg. Re-run after adding films.
"""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FONTS = Path(__file__).resolve().parent / "fonts"
POPPINS = str(FONTS / "Poppins-Bold.ttf")
INTER = str(FONTS / "Inter-Medium.otf")
INTER_B = str(FONTS / "Inter-SemiBold.otf")
MONO = str(FONTS / "DejaVuSansMono.ttf")
W, H = 1200, 630
BG, BLUE, ORANGE, WHITE, MUTED = "#0F1117", "#58C4DD", "#EE4C2C", "#FFFFFF", "#8B93A7"
VIRIDIS = [(0x44, 0x01, 0x54), (0x3B, 0x52, 0x8B), (0x21, 0x91, 0x8C), (0x5E, 0xC9, 0x62), (0xFD, 0xE7, 0x25)]
DEST = OUT / "assets/og"
DEST.mkdir(parents=True, exist_ok=True)

logo_png = Path("/tmp/og-logo.png")
subprocess.run(["rsvg-convert", "-h", "64", str(OUT / "assets/img/deepmanim-logo-horizontal-dark.svg"), "-o", str(logo_png)], check=True)
LOGO = Image.open(logo_png).convert("RGBA")


def font(path, size):
    return ImageFont.truetype(path, size)


def viridis_bar(img, y, h):
    d = ImageDraw.Draw(img)
    for x in range(W):
        t = x / (W - 1) * (len(VIRIDIS) - 1)
        i = min(int(t), len(VIRIDIS) - 2)
        f = t - i
        c = tuple(round(VIRIDIS[i][k] * (1 - f) + VIRIDIS[i + 1][k] * f) for k in range(3))
        d.line([(x, y), (x, y + h)], fill=c)


def grid(img, step=40):
    d = ImageDraw.Draw(img)
    for x in range(0, W, step):
        d.line([(x, 0), (x, H)], fill="#141A24")
    for y in range(0, H, step):
        d.line([(0, y), (W, y)], fill="#141A24")


def wrap(d, text, f, width, max_lines):
    words, lines, cur = text.split(), [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if d.textlength(test, font=f) <= width:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while d.textlength(lines[-1] + "...", font=f) > width and " " in lines[-1]:
            lines[-1] = lines[-1].rsplit(" ", 1)[0]
        lines[-1] += "..."
    return lines


def chip(d, xy, text, color, f):
    x, y = xy
    tw = d.textlength(text, font=f)
    d.rounded_rectangle([x, y, x + tw + 28, y + 40], radius=8, outline=color, width=2, fill="#12151D")
    d.text((x + 14, y + 20), text, font=f, fill=color, anchor="lm")
    return x + tw + 28 + 12


def card(name, title, kicker_chips, subtitle="", poster=None, relation=None, big=False):
    img = Image.new("RGB", (W, H), BG)
    grid(img)
    d = ImageDraw.Draw(img)
    text_w = 490 if poster else 1040
    x0 = 64
    # chips
    fx = font(INTER_B, 22)
    cx = x0
    for t, c in kicker_chips:
        cx = chip(d, (cx, 64), t, c, fx)
    # title
    max_lines = 3 if poster else 2
    for size in ((64, 58, 52, 46) if big else (52, 46, 42, 38, 34) if poster else (60, 54, 48, 42)):
        ft = font(POPPINS, size)
        lines = wrap(d, title, ft, text_w, 99)
        if len(lines) <= max_lines:
            break
    lines = wrap(d, title, ft, text_w, max_lines)
    y = 140
    for l in lines:
        d.text((x0, y), l, font=ft, fill=WHITE)
        y += int(size * 1.15)
    if subtitle:
        fs = font(INTER, 26)
        for l in wrap(d, subtitle, fs, text_w, 3):
            y += 6
            d.text((x0, y + 10), l, font=fs, fill="#B4BBCB")
            y += 36
    if relation:
        fm = font(MONO, 30)
        rl = wrap(d, relation, fm, 1040, 2)
        ry = max(y + 30, 380)
        d.rounded_rectangle([x0 - 4, ry - 18, x0 + 1072, ry + 26 + 42 * len(rl)], radius=14, fill="#151B26", outline="#2A3346", width=2)
        d.rectangle([x0 - 4, ry - 18, x0 + 2, ry + 26 + 42 * len(rl)], fill="#A78BFA")
        for i, l in enumerate(rl):
            d.text((x0 + 22, ry + 2 + 42 * i), l, font=fm, fill="#9CDCEB")
    if poster:
        p = Image.open(poster).convert("RGB").resize((528, 297), Image.LANCZOS)
        px, py = W - 528 - 56, 150
        d.rounded_rectangle([px - 10, py - 44, px + 538, py + 307], radius=16, fill="#0B0D12", outline="#2A3346", width=2)
        for i, c in enumerate(["#EE4C2C", "#2A3142", "#2A3142"]):
            d.ellipse([px + 6 + i * 20, py - 30, px + 18 + i * 20, py - 18], fill=c)
        img.paste(p, (px, py))
        # play button
        cxp, cyp = px + 264, py + 148
        d.ellipse([cxp - 38, cyp - 38, cxp + 38, cyp + 38], fill=ORANGE)
        d.polygon([(cxp - 12, cyp - 20), (cxp - 12, cyp + 20), (cxp + 22, cyp)], fill=WHITE)
    # footer: logo + domain
    img.paste(LOGO, (x0, H - 64 - 52), LOGO)
    d.text((W - 64, H - 64 - 20), "deepmanim.org", font=font(INTER_B, 26), fill=MUTED, anchor="rm")
    viridis_bar(img, H - 10, 10)
    img.save(DEST / f"{name}.jpg", quality=80, optimize=False, progressive=True)


cat = json.loads(CAT.read_text())
items = cat["items"]
films = [c for c in items if c["film"]]
n = len(films)
card("home", "Watch the math inside PyTorch move.", [("manim-torch " + cat["package"]["version"], ORANGE), ("Open source", BLUE)],
     f"{n} films of the mathematics inside PyTorch. Every number is computed by PyTorch.",
     poster=OUT / films[[c["id"] for c in films].index("L.03")]["film"]["poster"], big=True)
card("films", "Every film, every concept", [(f"{n} films", ORANGE), (f"{len(items)} concepts", BLUE)],
     "The manim-torch film gallery: search by concept or PyTorch API, preview every film.",
     poster=OUT / films[[c["id"] for c in films].index("D.10")]["film"]["poster"])
tracks = {"foundations": ("Mathematical foundations", "Tensors, linear algebra, calculus and autograd, spectral methods."),
          "ml": ("Machine learning", "Probability, information theory, numerics and optimization."),
          "dl": ("Deep learning", "Layers, convolution, sequences, attention and distributed systems.")}
for k, (t, s) in tracks.items():
    tf = [c for c in films if c["track"] == k]
    ti = [c for c in items if c["track"] == k]
    label = f"{len(tf)} films" if tf else "In production"
    card(f"track-{k}", t + " gallery", [(label, ORANGE), (f"{len(ti)} concepts", BLUE)], s,
         poster=OUT / tf[0]["film"]["poster"] if tf else None,
         relation=None if tf else "  ·  ".join(c["relation"] for c in ti[:2]))
card("gallery", "Long-form films", [("Gallery", ORANGE), ("manim-torch · ML-manim · DL-manim", BLUE)],
     "The complete films, from the first picture to the last equation.",
     poster=OUT / films[[c["id"] for c in films].index("L.03")]["film"]["poster"])
card("docs", "manim-torch documentation", [("Docs", BLUE), ("pip install manim-torch", ORANGE)],
     "Install, render your first scene, the film standard, adding a film and the full API reference.")
card("concepts", "196 concepts of the mathematics inside PyTorch", [("Encyclopedia", BLUE), ("13 domains", ORANGE)],
     "Every idea with its equation, its PyTorch API and an animation plan.")
for c in films:
    f = c["film"]
    card(f"film-{f['file']}", f["title"], [(c["id"], ORANGE), (c["domain_name"], BLUE), ("Film", "#5EC962")],
         poster=OUT / f["poster"])
for c in items:
    chips = [(c["id"], ORANGE if c["film"] else BLUE), (c["domain_name"], BLUE), (c["difficulty"], "#5EC962")]
    if c["film"]:
        card(f"concept-{c['slug']}", c["title"], chips, poster=OUT / c["film"]["poster"])
    else:
        card(f"concept-{c['slug']}", c["title"], chips, relation=c["relation"])
print(len(list(DEST.glob("*.jpg"))), "images")
