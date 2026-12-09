"""Procedural flat-lay product images for the synthetic catalogue (demo integration layer).

The catalogue is synthetic and has no product photos, so each item is drawn from its attributes (category, colour,
pattern, style): a garment silhouette on a white background, the input format virtual try-on models expect for a
garment. These are schematic drawings, NOT photos of real products, and they are deterministic (seeded by item id).
"""

from __future__ import annotations

import io
import random
from functools import lru_cache
from typing import Iterable, Optional

from PIL import Image, ImageDraw, ImageFilter

from fashion_nlu.dialogue.catalog import ACCESSORIES, BOTTOMS, FULL, OUTER, SHOES, TOPS, Item

W, H = 768, 1024  # 3:4, the resolution CatVTON uses (768 x 1024)

COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "orange": (230, 126, 34), "purple": (142, 68, 173), "navy": (31, 45, 90), "brown": (121, 85, 61),
    "white": (243, 243, 238), "pink": (236, 135, 170), "green": (46, 139, 87), "grey": (128, 128, 128),
    "black": (34, 34, 36), "beige": (222, 203, 164), "blue": (52, 120, 200), "red": (200, 40, 45),
    "yellow": (240, 200, 40),
}
MULTI = [(200, 40, 45), (240, 200, 40), (52, 120, 200), (46, 139, 87), (142, 68, 173)]
LONG_SLEEVE_TOPS = {"shirt", "blouse", "sweater", "hoodie", "sweatshirt"}


def cloth_type(category: str) -> Optional[str]:
    """CatVTON garment type for photo try-on; None for items it cannot render (shoes, accessories)."""
    if category in TOPS or category in OUTER:
        return "upper"
    if category in BOTTOMS:
        return "lower"
    if category in FULL:
        return "overall"
    return None


def base_rgb(color: str) -> tuple[int, int, int]:
    return COLOR_RGB.get(color, MULTI[0])


def _shade(rgb: tuple[int, int, int], f: float) -> tuple[int, int, int]:
    """f < 1 darkens, f > 1 lightens (towards white)."""
    if f <= 1:
        return tuple(int(c * f) for c in rgb)  # type: ignore[return-value]
    return tuple(int(c + (255 - c) * (f - 1)) for c in rgb)  # type: ignore[return-value]


def _contrast(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return (245, 245, 240) if lum < 140 else (40, 40, 44)


# ------------------------------------------------------------------ patterns (full-canvas fill images)
def _fill(item: Item) -> Image.Image:
    rng = random.Random(item.id)
    base = base_rgb(item.color)
    img = Image.new("RGB", (W, H), base)
    d = ImageDraw.Draw(img)
    if item.color == "multicolor":  # colour blocks
        cols = rng.sample(MULTI, 4)
        for k, c in enumerate(cols):
            d.rectangle([0, k * H // 4, W, (k + 1) * H // 4], fill=c)
        base = cols[0]
    alt = _contrast(base)
    p = item.pattern
    if p == "striped":
        # Thin, softened stripes: the try-on model reads wide white bands on a dark garment as a light garment
        # (black striped trousers came out white), so the base colour must dominate the picture.
        line = tuple((a + 2 * b) // 3 for a, b in zip(alt, base))
        for y in range(0, H, 44):
            d.rectangle([0, y, W, y + 5], fill=line)
    elif p == "checked":
        dark = _shade(base, 0.62)
        for x in range(0, W, 64):
            d.rectangle([x, 0, x + 22, H], fill=dark)
        for y in range(0, H, 64):
            d.rectangle([0, y, W, y + 22], fill=dark)
        for x in range(0, W, 64):
            for y in range(0, H, 64):
                d.rectangle([x, y, x + 22, y + 22], fill=_shade(base, 0.4))
    elif p == "polka-dot":
        r = 11
        for j, y in enumerate(range(20, H, 56)):
            for x in range(20 + (28 if j % 2 else 0), W, 56):
                d.ellipse([x - r, y - r, x + r, y + r], fill=alt)
    elif p == "floral":
        petals = [alt, (236, 135, 170), (240, 200, 40)]
        for _ in range(170):
            x, y, s = rng.randrange(W), rng.randrange(H), rng.randrange(9, 16)
            c = rng.choice(petals)
            for ox, oy in ((0, -s), (s, 0), (0, s), (-s, 0)):
                d.ellipse([x + ox - s, y + oy - s, x + ox + s, y + oy + s], fill=c)
            d.ellipse([x - s // 2, y - s // 2, x + s // 2, y + s // 2], fill=(250, 220, 90))
    elif p == "printed":
        for _ in range(26):
            x, y, s = rng.randrange(W), rng.randrange(H), rng.randrange(30, 70)
            c = rng.choice([alt, _shade(base, 0.6), _shade(base, 1.5)])
            if rng.random() < 0.5:
                d.polygon([(x, y - s), (x + s, y + s), (x - s, y + s)], fill=c)
            else:
                d.ellipse([x - s, y - s, x + s, y + s], outline=c, width=8)
    return img


# ------------------------------------------------------------------ silhouettes (polygons in a box)
Pt = tuple[float, float]


def _map(pts: Iterable[Pt], box: tuple[float, float, float, float]) -> list[Pt]:
    x0, y0, x1, y1 = box
    return [(x0 + (x1 - x0) * u, y0 + (y1 - y0) * v) for u, v in pts]


def _top_polygon(long_sleeve: bool, hem: float) -> list[Pt]:
    """Normalised (0..1) T-shape: neck at top centre, sleeves out to the sides."""
    if long_sleeve:
        sl = [(0.03, 0.60), (0.14, 0.63), (0.25, 0.30)]
    else:
        sl = [(0.08, 0.34), (0.19, 0.40), (0.26, 0.28)]
    left = [(0.40, 0.10), (0.24, 0.14), *sl, (0.26, hem)]  # neck, shoulder, cuff out, cuff in, armpit, hem
    right = [(1 - u, v) for u, v in reversed(left)]          # the same points mirrored, walking back up
    return left + right + [(0.5, 0.17)]                      # close through the neckline dip


def _trousers_polygon(hem: float) -> list[Pt]:
    return [(0.28, 0.08), (0.72, 0.08), (0.76, hem), (0.54, hem), (0.5, 0.36), (0.46, hem), (0.24, hem)]


def _skirt_polygon() -> list[Pt]:
    return [(0.32, 0.12), (0.68, 0.12), (0.84, 0.72), (0.16, 0.72)]


def _dress_polygon() -> list[Pt]:
    return [(0.38, 0.08), (0.44, 0.08), (0.5, 0.15), (0.56, 0.08), (0.62, 0.08), (0.66, 0.40), (0.86, 0.95),
            (0.14, 0.95), (0.34, 0.40)]


def _shapes(item: Item) -> list[tuple[list[Pt], str]]:
    """Polygons (canvas pixels) with a role: 'garment' is pattern-filled, 'inner' is a white undershirt."""
    c, s = item.category, item.style
    full = (0, 0, W, H)
    if c in TOPS:
        long_sleeve = (c in LONG_SLEEVE_TOPS or s == "long-sleeve") and s != "short-sleeve"
        hem = 0.62 if s == "cropped" else 0.82
        out = [(_map(_top_polygon(long_sleeve, hem), full), "garment")]
        if c == "hoodie":
            out.insert(0, (_map([(0.36, 0.13), (0.38, 0.03), (0.5, 0.0), (0.62, 0.03), (0.64, 0.13)], full), "garment"))
        return out
    if c in OUTER:
        hem = {"coat": 0.95, "blazer": 0.80}.get(c, 0.84)
        return [(_map(_top_polygon(True, hem), full), "garment"),
                (_map([(0.42, 0.11), (0.58, 0.11), (0.5, 0.45)], full), "inner")]
    if c in ("jeans", "trousers"):
        return [(_map(_trousers_polygon(0.95), full), "garment")]
    if c == "shorts":
        return [(_map(_trousers_polygon(0.55), (0, 0.1 * H, W, H)), "garment")]
    if c == "skirt":
        return [(_map(_skirt_polygon(), (0, 0.05 * H, W, H)), "garment")]
    if c == "dress":
        return [(_map(_dress_polygon(), full), "garment")]
    if c == "suit":
        jacket = (0.08 * W, 0.0, 0.92 * W, 0.56 * H)
        legs = (0.12 * W, 0.50 * H, 0.88 * W, 1.0 * H)
        return [(_map(_trousers_polygon(0.97), legs), "garment"),
                (_map(_top_polygon(True, 0.95), jacket), "garment"),
                (_map([(0.42, 0.11), (0.58, 0.11), (0.5, 0.5)], jacket), "inner")]
    if c in SHOES:  # a pair seen from the side, one above the other
        top = 0.0 if c == "boots" else 0.35
        shoe = [(0.10, top), (0.42, top), (0.48, 0.55), (0.82, 0.66), (0.90, 1.0), (0.10, 1.0)]
        return [(_map(shoe, (0.05 * W, 0.08 * H, 0.95 * W, 0.45 * H)), "garment"),
                (_map(shoe, (0.05 * W, 0.55 * H, 0.95 * W, 0.92 * H)), "garment")]
    if c == "bag":
        return [(_map([(0.2, 0.35), (0.8, 0.35), (0.86, 0.85), (0.14, 0.85)], full), "garment")]
    if c == "belt":
        return [(_map([(0.05, 0.46), (0.95, 0.46), (0.95, 0.54), (0.05, 0.54)], full), "garment")]
    if c == "scarf":
        return [(_map([(0.30, 0.05), (0.70, 0.05), (0.62, 0.95), (0.38, 0.95)], full), "garment")]
    if c == "hat":
        return [(_map([(0.30, 0.30), (0.70, 0.30), (0.74, 0.55), (0.90, 0.60), (0.10, 0.60), (0.26, 0.55)], full), "garment")]
    return [(_map([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)], full), "garment")]


def _details(d: ImageDraw.ImageDraw, item: Item, line: tuple[int, int, int]) -> None:
    """Seams, collars, buttons and pockets, drawn in a darker shade so the garment reads as clothing."""
    c = item.category
    if c in ("shirt", "blouse", "polo"):
        d.polygon([(0.40 * W, 0.10 * H), (0.5 * W, 0.17 * H), (0.44 * W, 0.21 * H)], outline=line, width=4)
        d.polygon([(0.60 * W, 0.10 * H), (0.5 * W, 0.17 * H), (0.56 * W, 0.21 * H)], outline=line, width=4)
        n = 3 if c == "polo" else 6
        for k in range(n):
            y = (0.22 + 0.09 * k) * H
            d.ellipse([0.5 * W - 6, y - 6, 0.5 * W + 6, y + 6], outline=line, width=3)
    if c in ("sweater", "sweatshirt", "hoodie"):
        d.line([(0.26 * W, 0.78 * H), (0.74 * W, 0.78 * H)], fill=line, width=5)
    if c == "hoodie":
        d.rectangle([0.36 * W, 0.56 * H, 0.64 * W, 0.72 * H], outline=line, width=4)
    if c in OUTER or c == "suit":  # front opening and buttons (the suit jacket is drawn in the top 56%)
        y0, y1, first, gap = (0.28, 0.52, 0.32, 0.06) if c == "suit" else (0.45, 0.80, 0.50, 0.10)
        d.line([(0.5 * W, y0 * H), (0.5 * W, y1 * H)], fill=line, width=4)
        for k in range(3):
            y = (first + gap * k) * H
            d.ellipse([0.5 * W - 8, y - 8, 0.5 * W + 8, y + 8], fill=line)
    if c in ("jeans", "trousers"):
        d.line([(0.28 * W, 0.14 * H), (0.72 * W, 0.14 * H)], fill=line, width=5)
        if c == "jeans":
            d.arc([0.30 * W, 0.10 * H, 0.42 * W, 0.24 * H], 0, 90, fill=(230, 190, 90), width=4)
            d.arc([0.58 * W, 0.10 * H, 0.70 * W, 0.24 * H], 90, 180, fill=(230, 190, 90), width=4)


@lru_cache(maxsize=256)
def _render_cached(key: tuple) -> bytes:
    item = Item(*key)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    mask = Image.new("L", (W, H), 0)
    md = ImageDraw.Draw(mask)
    inner = Image.new("L", (W, H), 0)
    idr = ImageDraw.Draw(inner)
    shapes = _shapes(item)
    for poly, role in shapes:
        (md if role == "garment" else idr).polygon(poly, fill=255)
    fill = _fill(item)
    canvas.paste(fill, (0, 0), mask)
    canvas.paste((248, 248, 246), (0, 0), inner)
    # Soft shading towards the edges for some depth.
    edge = mask.filter(ImageFilter.GaussianBlur(18))
    shade = Image.new("RGB", (W, H), (0, 0, 0))
    dark = Image.eval(edge, lambda v: max(0, min(70, (255 - v) // 3)) if v > 0 else 0)
    dark = Image.composite(dark, Image.new("L", (W, H), 0), mask)
    canvas = Image.composite(shade, canvas, dark)
    d = ImageDraw.Draw(canvas)
    line = _shade(base_rgb(item.color) if item.color != "multicolor" else (90, 90, 90), 0.55)
    for poly, role in shapes:
        d.polygon(poly, outline=line, width=4)
    _details(d, item, line)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _key(item: Item) -> tuple:
    return (item.id, item.category, item.color, item.style, item.material, item.pattern, item.price)


def render_png(item: Item) -> bytes:
    """PNG bytes of the item's flat-lay image (768 x 1024, white background)."""
    return _render_cached(_key(item))


def render(item: Item) -> Image.Image:
    return Image.open(io.BytesIO(render_png(item))).convert("RGB")
