#!/usr/bin/env python3
"""Generate crisp 32x32 pixel-art mascots for all extended sanoTTS Playground languages.

Matches the exact visual language of generate_mascots.py:
- 32x32 logical RGBA canvas, #252525 pixel outlines, Saanotts warm palette
- Floor shadow, 1-px white eye highlights, miniature 6x5 country/regional flag badge
- 8x NEAREST upscale onto #FAF8F4 graph-paper grid (#EEEAE4 / #E8E3DC)
"""

from pathlib import Path
from PIL import Image, ImageDraw, PngImagePlugin

HERE = Path(__file__).resolve().parent
LOGICAL = 32
SCALE = 8
SIZE = LOGICAL * SCALE

# Core Saanotts palette (identical to generate_mascots.py) + curated natural accents
BG = "#FAF8F4"
GRID = "#EEEAE4"
GRID_BOLD = "#E8E3DC"
OUTLINE = "#252525"
INK = "#3C3A37"
WHITE = "#FFFDF8"
CREAM = "#F1E5CF"
SHADOW = "#D8D3CC"
CRIMSON = "#DC143C"
CRIMSON_DARK = "#A90F2E"
RED = "#C62E3E"
BLUE = "#2855A6"
NAVY = "#153B6B"
YELLOW = "#F7C843"
ORANGE = "#F07B28"
ORANGE_DARK = "#B64A24"
BROWN = "#8D4A34"
BROWN_DARK = "#5B332C"
TAN = "#C98958"
GREEN = "#278B59"
GREEN_DARK = "#186B44"
TEAL = "#147C79"
SILVER = "#C9C8C3"
SILVER_DARK = "#888985"
GREY = "#8E9296"
GREY_DARK = "#5E6367"
SKY = "#3E8FD0"
GOLD = "#E9A72C"
PINK = "#E39A9A"

# Extended natural hues matching Saanotts warmth
MAROON = "#7E2432"
RUST = "#C44B2A"
SAND = "#DEC196"
SLATE = "#4C5866"
SLATE_LIGHT = "#7B8794"
TURQUOISE = "#22A6A8"
VIOLET = "#6C4A8C"
LAVENDER = "#988AA6"
CORAL = "#E86E78"
OLIVE = "#6F823E"
CHARCOAL = "#33363A"
AMBER = "#DF9828"
MINT = "#64B88A"
ICE = "#E3ECF2"


def rect(d, box, color, outline=None):
    d.rectangle(box, fill=color, outline=outline)


def px(d, x, y, color):
    if 0 <= x < LOGICAL and 0 <= y < LOGICAL:
        d.point((x, y), fill=color)


def ellipse(d, box, color, outline=None, width=1):
    d.ellipse(box, fill=color, outline=outline, width=width)


def poly(d, points, color, outline=None):
    d.polygon(points, fill=color)
    if outline:
        d.line(points + [points[0]], fill=outline, width=1, joint="curve")


def common_canvas():
    im = Image.new("RGBA", (LOGICAL, LOGICAL), (0, 0, 0, 0))
    return im, ImageDraw.Draw(im)


def floor_shadow(d, x0=6, x1=26, y=27):
    rect(d, (x0 + 2, y + 1, x1 + 1, y + 2), SHADOW)
    rect(d, (x0, y, x1, y + 1), "#E2DED8")


def face(d, eyes, smile_y=None):
    for x, y in eyes:
        px(d, x, y, OUTLINE)
        if x + 1 < LOGICAL and y - 1 >= 0:
            px(d, x + 1, y - 1, WHITE)
    if smile_y is not None:
        px(d, 15, smile_y, OUTLINE)
        px(d, 16, smile_y + 1, OUTLINE)
        px(d, 17, smile_y, OUTLINE)


# ---------------------------------------------------------------------------
# Miniature 6x5 outlined flag badges (exact match to generate_mascots.py)
# ---------------------------------------------------------------------------

def hband(d, x, y, top, mid, bot):
    rect(d, (x, y, x + 5, y + 4), OUTLINE)
    rect(d, (x + 1, y + 1, x + 4, y + 1), top)
    rect(d, (x + 1, y + 2, x + 4, y + 2), mid)
    rect(d, (x + 1, y + 3, x + 4, y + 3), bot)


def h2band(d, x, y, top, bot):
    rect(d, (x, y, x + 5, y + 4), OUTLINE)
    rect(d, (x + 1, y + 1, x + 4, y + 2), top)
    rect(d, (x + 1, y + 3, x + 4, y + 3), bot)


def vband(d, x, y, left, mid, right):
    rect(d, (x, y, x + 5, y + 4), OUTLINE)
    rect(d, (x + 1, y + 1, x + 1, y + 3), left)
    rect(d, (x + 2, y + 1, x + 3, y + 3), mid)
    rect(d, (x + 4, y + 1, x + 4, y + 3), right)


def nordic(d, x, y, bg, cross, edge=None):
    rect(d, (x, y, x + 5, y + 4), OUTLINE)
    rect(d, (x + 1, y + 1, x + 4, y + 3), bg)
    if edge:
        rect(d, (x + 2, y + 1, x + 2, y + 3), edge)
        rect(d, (x + 1, y + 2, x + 4, y + 2), edge)
    rect(d, (x + 2, y + 1, x + 2, y + 3), cross)
    rect(d, (x + 1, y + 2, x + 4, y + 2), cross)


def draw_flag(d, code, x, y):
    # Clamp cleanly inside 32x32
    x = max(1, min(25, x))
    y = max(1, min(25, y))

    if code == "NP":
        # Exact Nepal double-pennon matching generate_mascots.py
        x = min(23, x)
        y = min(20, y)
        outer = [(x, y), (x + 6, y + 4), (x + 3, y + 4),
                 (x + 7, y + 9), (x, y + 9)]
        poly(d, outer, NAVY, OUTLINE)
        inner = [(x + 1, y + 1), (x + 5, y + 3), (x + 2, y + 3),
                 (x + 6, y + 8), (x + 1, y + 8)]
        poly(d, inner, CRIMSON)
        px(d, x + 2, y + 2, WHITE)
        px(d, x + 2, y + 6, WHITE)
        px(d, x + 3, y + 6, WHITE)
        return

    if code == "IN":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 1), "#E88B2D")
        rect(d, (x + 1, y + 2, x + 4, y + 2), WHITE)
        rect(d, (x + 1, y + 3, x + 4, y + 3), GREEN)
        px(d, x + 2, y + 2, BLUE)
    elif code == "ID":
        h2band(d, x, y, RED, WHITE)
    elif code == "PL":
        h2band(d, x, y, WHITE, CRIMSON)
    elif code == "NL":
        hband(d, x, y, RED, WHITE, BLUE)
    elif code == "BD":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), GREEN_DARK)
        rect(d, (x + 2, y + 2, x + 3, y + 2), CRIMSON)
    elif code == "UA":
        h2band(d, x, y, SKY, YELLOW)
    elif code == "GR":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 1), BLUE)
        rect(d, (x + 1, y + 2, x + 4, y + 2), WHITE)
        rect(d, (x + 1, y + 3, x + 4, y + 3), BLUE)
        rect(d, (x + 1, y + 1, x + 2, y + 2), BLUE)
        px(d, x + 1, y + 1, WHITE)
    elif code == "KR":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), WHITE)
        px(d, x + 2, y + 2, CRIMSON)
        px(d, x + 3, y + 2, BLUE)
        px(d, x + 1, y + 1, INK)
        px(d, x + 4, y + 3, INK)
    elif code == "SE":
        nordic(d, x, y, BLUE, YELLOW)
    elif code == "PK":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), GREEN_DARK)
        rect(d, (x + 1, y + 1, x + 1, y + 3), WHITE)
        px(d, x + 3, y + 2, WHITE)
    elif code == "IR":
        hband(d, x, y, GREEN, WHITE, RED)
        px(d, x + 2, y + 2, RED)
    elif code == "ZA":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 1), RED)
        rect(d, (x + 1, y + 3, x + 4, y + 3), BLUE)
        rect(d, (x + 1, y + 2, x + 4, y + 2), GREEN)
        px(d, x + 1, y + 2, OUTLINE)
        px(d, x + 2, y + 1, YELLOW)
    elif code == "HU":
        hband(d, x, y, RED, WHITE, GREEN)
    elif code == "LV":
        hband(d, x, y, MAROON, WHITE, MAROON)
    elif code == "AL":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), CRIMSON)
        rect(d, (x + 2, y + 2, x + 3, y + 2), OUTLINE)
    elif code == "FI":
        nordic(d, x, y, WHITE, BLUE)
    elif code == "DK":
        nordic(d, x, y, CRIMSON, WHITE)
    elif code == "SI":
        hband(d, x, y, WHITE, BLUE, RED)
        px(d, x + 1, y + 1, BLUE)
    elif code == "LK":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 1, y + 3), GREEN)
        px(d, x + 1, y + 2, ORANGE)
        rect(d, (x + 2, y + 1, x + 4, y + 3), MAROON)
        px(d, x + 3, y + 2, YELLOW)
    elif code == "EU_BQ":
        # Basque Ikurriña: red, green saltire, white cross
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), RED)
        px(d, x + 1, y + 1, GREEN)
        px(d, x + 4, y + 3, GREEN)
        px(d, x + 4, y + 1, GREEN)
        px(d, x + 1, y + 3, GREEN)
        rect(d, (x + 2, y + 1, x + 2, y + 3), WHITE)
        rect(d, (x + 1, y + 2, x + 4, y + 2), WHITE)
    elif code == "BG":
        hband(d, x, y, WHITE, GREEN, RED)
    elif code == "CA_ES":
        # Catalan Senyera
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 1), YELLOW)
        rect(d, (x + 1, y + 2, x + 4, y + 2), RED)
        rect(d, (x + 1, y + 3, x + 4, y + 3), YELLOW)
        px(d, x + 2, y + 1, RED)
        px(d, x + 3, y + 3, RED)
    elif code == "EE":
        hband(d, x, y, SKY, OUTLINE, WHITE)
    elif code == "KZ":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), TURQUOISE)
        rect(d, (x + 2, y + 2, x + 3, y + 2), YELLOW)
    elif code == "CD":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), SKY)
        px(d, x + 1, y + 1, YELLOW)
        px(d, x + 1, y + 3, RED)
        px(d, x + 2, y + 2, RED)
        px(d, x + 3, y + 2, RED)
        px(d, x + 4, y + 1, RED)
    elif code == "NO":
        nordic(d, x, y, RED, BLUE)
        px(d, x + 1, y + 1, WHITE)
    elif code == "SK":
        hband(d, x, y, WHITE, BLUE, RED)
        px(d, x + 2, y + 2, RED)
        px(d, x + 2, y + 1, WHITE)
    elif code == "AM":
        hband(d, x, y, RED, BLUE, ORANGE)
    elif code == "TT_RU":
        hband(d, x, y, GREEN, WHITE, RED)
    elif code == "IS":
        nordic(d, x, y, BLUE, RED)
        px(d, x + 3, y + 1, WHITE)
    elif code == "LU":
        hband(d, x, y, RED, WHITE, SKY)
    elif code == "KU":
        # Kurdistan red/white/green + gold sun
        hband(d, x, y, RED, WHITE, GREEN)
        px(d, x + 2, y + 2, YELLOW)
        px(d, x + 3, y + 2, YELLOW)
    elif code == "CY_GB":
        # Wales white over green + red dragon dot
        h2band(d, x, y, WHITE, GREEN)
        rect(d, (x + 2, y + 2, x + 3, y + 2), CRIMSON)
    elif code == "MY":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 1), RED)
        rect(d, (x + 1, y + 2, x + 4, y + 2), WHITE)
        rect(d, (x + 1, y + 3, x + 4, y + 3), RED)
        rect(d, (x + 1, y + 1, x + 2, y + 2), NAVY)
        px(d, x + 1, y + 1, YELLOW)
    elif code == "PH":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 2), BLUE)
        rect(d, (x + 1, y + 3, x + 4, y + 3), RED)
        rect(d, (x + 1, y + 1, x + 1, y + 3), WHITE)
        px(d, x + 1, y + 2, YELLOW)
    elif code == "MM":
        hband(d, x, y, YELLOW, GREEN, RED)
        px(d, x + 2, y + 2, WHITE)
    elif code == "KH":
        hband(d, x, y, BLUE, RED, BLUE)
        rect(d, (x + 2, y + 2, x + 3, y + 2), WHITE)
    elif code == "LA":
        hband(d, x, y, RED, NAVY, RED)
        px(d, x + 2, y + 2, WHITE)
    elif code == "MN":
        vband(d, x, y, RED, BLUE, RED)
        px(d, x + 1, y + 2, YELLOW)
    elif code == "TB":
        # Himalayan snow peak badge
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), SKY)
        rect(d, (x + 1, y + 3, x + 4, y + 3), NAVY)
        px(d, x + 2, y + 2, WHITE)
        px(d, x + 3, y + 2, WHITE)
        px(d, x + 2, y + 1, GOLD)
    elif code == "AZ":
        hband(d, x, y, SKY, RED, GREEN)
        px(d, x + 2, y + 2, WHITE)
    elif code == "TJ":
        hband(d, x, y, RED, WHITE, GREEN)
        px(d, x + 2, y + 2, GOLD)
    elif code == "KG":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), CRIMSON)
        rect(d, (x + 2, y + 2, x + 3, y + 2), YELLOW)
    elif code == "BA_RU":
        hband(d, x, y, BLUE, WHITE, GREEN)
        px(d, x + 2, y + 2, YELLOW)
    elif code == "CV_RU":
        h2band(d, x, y, YELLOW, MAROON)
    elif code == "NG":
        vband(d, x, y, GREEN, WHITE, GREEN)
    elif code == "SO":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), SKY)
        px(d, x + 2, y + 2, WHITE)
    elif code == "ET":
        hband(d, x, y, GREEN, YELLOW, RED)
        px(d, x + 2, y + 2, BLUE)
    elif code == "RW":
        hband(d, x, y, SKY, YELLOW, GREEN)
        px(d, x + 4, y + 1, YELLOW)
    elif code == "BI":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), GREEN)
        rect(d, (x + 2, y + 1, x + 3, y + 1), RED)
        rect(d, (x + 2, y + 3, x + 3, y + 3), RED)
        px(d, x + 2, y + 2, WHITE)
    elif code == "MG":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 1, y + 3), WHITE)
        rect(d, (x + 2, y + 1, x + 4, y + 2), RED)
        rect(d, (x + 2, y + 3, x + 4, y + 3), GREEN)
    elif code == "MW":
        hband(d, x, y, OUTLINE, RED, GREEN)
        px(d, x + 2, y + 1, RED)
    elif code == "ZW":
        hband(d, x, y, GREEN, YELLOW, RED)
        rect(d, (x + 1, y + 1, x + 1, y + 3), WHITE)
        px(d, x + 1, y + 2, RED)
    elif code == "UG":
        hband(d, x, y, OUTLINE, YELLOW, RED)
        px(d, x + 2, y + 2, WHITE)
    elif code == "KE":
        hband(d, x, y, OUTLINE, RED, GREEN)
        px(d, x + 2, y + 2, WHITE)
    elif code == "ZM":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), GREEN)
        px(d, x + 3, y + 3, RED)
        px(d, x + 4, y + 3, ORANGE)
        px(d, x + 4, y + 1, GOLD)
    elif code == "GH":
        hband(d, x, y, RED, YELLOW, GREEN)
        px(d, x + 2, y + 2, OUTLINE)
    elif code == "BJ":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 1, y + 3), GREEN)
        rect(d, (x + 2, y + 1, x + 4, y + 2), YELLOW)
        rect(d, (x + 2, y + 3, x + 4, y + 3), RED)
    elif code == "ML":
        vband(d, x, y, GREEN, YELLOW, RED)
    elif code == "CI":
        vband(d, x, y, ORANGE, WHITE, GREEN)
    elif code == "BF":
        h2band(d, x, y, RED, GREEN)
        px(d, x + 2, y + 2, YELLOW)
    elif code == "SN":
        vband(d, x, y, GREEN, YELLOW, RED)
        px(d, x + 2, y + 2, GREEN)
    elif code == "CF":
        hband(d, x, y, BLUE, GREEN, YELLOW)
        rect(d, (x + 2, y + 1, x + 3, y + 3), RED)
        px(d, x + 1, y + 1, YELLOW)
    elif code == "HT":
        h2band(d, x, y, BLUE, RED)
        px(d, x + 2, y + 2, WHITE)
    elif code == "PY":
        hband(d, x, y, RED, WHITE, BLUE)
        px(d, x + 2, y + 2, GOLD)
    elif code == "BO":
        hband(d, x, y, RED, YELLOW, GREEN)
    elif code == "PE":
        vband(d, x, y, RED, WHITE, RED)
    elif code == "PG":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), RED)
        poly(d, [(x + 1, y + 1), (x + 1, y + 3), (x + 4, y + 3)], OUTLINE)
        px(d, x + 3, y + 1, YELLOW)
        px(d, x + 2, y + 3, WHITE)
    elif code == "FJ":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), SKY)
        rect(d, (x + 1, y + 1, x + 2, y + 2), NAVY)
        px(d, x + 1, y + 1, RED)
        px(d, x + 4, y + 2, RED)
    elif code == "WS":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), CRIMSON)
        rect(d, (x + 1, y + 1, x + 2, y + 2), NAVY)
        px(d, x + 1, y + 1, WHITE)
    elif code == "BT":
        rect(d, (x, y, x + 5, y + 4), OUTLINE)
        rect(d, (x + 1, y + 1, x + 4, y + 3), ORANGE)
        poly(d, [(x + 1, y + 1), (x + 4, y + 1), (x + 1, y + 3)], YELLOW)
        px(d, x + 2, y + 2, WHITE)
        px(d, x + 3, y + 2, WHITE)
    elif code == "FO":
        nordic(d, x, y, WHITE, RED)
        px(d, x + 1, y + 1, BLUE)
    else:
        raise ValueError(f"Unknown flag code: {code}")


# ---------------------------------------------------------------------------
# 22 Hand-crafted 32x32 pixel-art species archetypes
# ---------------------------------------------------------------------------

def draw_eagle(flag, body=WHITE, wing=SILVER, head=None, beak=YELLOW,
               crown=False, spiky_crest=False):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    head = head or body
    # Tail feathers
    poly(d, [(9, 22), (4, 24), (7, 27), (13, 25)], wing, OUTLINE)
    # Spread majestic wings
    poly(d, [(10, 13), (3, 9), (4, 17), (10, 21)], wing, OUTLINE)
    poly(d, [(22, 13), (28, 9), (27, 17), (21, 21)], wing, OUTLINE)
    # Body & chest
    ellipse(d, (10, 12, 22, 26), body, OUTLINE)
    ellipse(d, (12, 6, 21, 14), head, OUTLINE)
    if crown:
        poly(d, [(13, 6), (14, 3), (16, 5), (17, 3), (19, 5), (20, 6)], GOLD, OUTLINE)
    if spiky_crest:
        for cx, cy in [(12, 4), (15, 3), (18, 3), (21, 5)]:
            d.line([(16, 7), (cx, cy)], fill=OUTLINE, width=1)
            px(d, cx, cy, CREAM)
    # Subtle feather accents on wings
    d.line([(5, 13), (9, 15)], fill=SILVER_DARK if body == WHITE else OUTLINE, width=1)
    d.line([(26, 13), (22, 15)], fill=SILVER_DARK if body == WHITE else OUTLINE, width=1)
    # Hooked beak
    poly(d, [(20, 9), (26, 10), (24, 13), (20, 12)], beak, OUTLINE)
    if head in (CHARCOAL, INK, OUTLINE):
        px(d, 17, 9, GOLD)
        px(d, 18, 8, WHITE)
    else:
        face(d, [(17, 9)])
    # Talons
    rect(d, (12, 26, 14, 28), YELLOW, outline=OUTLINE)
    rect(d, (18, 26, 20, 28), YELLOW, outline=OUTLINE)
    draw_flag(d, flag, 17, 21)
    return im


def draw_lion(flag, body=GOLD, mane=BROWN, belly=CREAM, nose=BROWN_DARK,
              tail_tuft=None):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    tail_tuft = tail_tuft or mane
    # Curled tail with tuft
    d.line([(10, 22), (5, 21), (4, 16), (6, 13)], fill=OUTLINE, width=2)
    d.line([(10, 22), (5, 21), (4, 16)], fill=body, width=1)
    ellipse(d, (4, 11, 8, 15), tail_tuft, OUTLINE)
    # Seated body & paws
    ellipse(d, (10, 16, 23, 27), body, OUTLINE)
    ellipse(d, (13, 19, 20, 26), belly)
    rect(d, (10, 25, 14, 28), body, outline=OUTLINE)
    rect(d, (19, 25, 23, 28), body, outline=OUTLINE)
    # Big scalloped mane
    ellipse(d, (8, 4, 25, 20), mane, OUTLINE)
    # Ears peeking through mane
    ellipse(d, (9, 5, 13, 9), body, OUTLINE)
    ellipse(d, (20, 5, 24, 9), body, OUTLINE)
    # Face & muzzle
    ellipse(d, (11, 7, 22, 18), body, OUTLINE)
    ellipse(d, (13, 12, 20, 17), belly)
    face(d, [(13, 11), (19, 11)])
    px(d, 16, 13, nose)
    px(d, 17, 13, nose)
    d.line([(15, 15), (16, 16), (18, 15)], fill=OUTLINE, width=1)
    draw_flag(d, flag, 19, 21)
    return im


def draw_tiger(flag, body=ORANGE, stripe=OUTLINE, belly=WHITE, eye_ring=None):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    # Striped tail
    poly(d, [(10, 22), (4, 20), (3, 15), (6, 14), (7, 19), (11, 21)], body, OUTLINE)
    px(d, 5, 17, stripe)
    px(d, 5, 20, stripe)
    # Seated body
    ellipse(d, (10, 15, 23, 27), body, OUTLINE)
    ellipse(d, (13, 18, 20, 26), belly)
    for y in (19, 22):
        rect(d, (11, y, 13, y), stripe)
        rect(d, (20, y, 22, y), stripe)
    # Ears & round tiger head
    ellipse(d, (9, 5, 14, 10), body, OUTLINE)
    ellipse(d, (19, 5, 24, 10), body, OUTLINE)
    px(d, 11, 7, PINK)
    px(d, 21, 7, PINK)
    ellipse(d, (9, 7, 24, 19), body, OUTLINE)
    # Forehead & cheek stripes
    rect(d, (16, 8, 17, 10), stripe)
    px(d, 14, 9, stripe)
    px(d, 19, 9, stripe)
    rect(d, (10, 13, 12, 13), stripe)
    rect(d, (21, 13, 23, 13), stripe)
    # Muzzle
    ellipse(d, (13, 13, 20, 18), belly)
    if eye_ring:
        px(d, 13, 12, eye_ring)
        px(d, 20, 12, eye_ring)
    face(d, [(13, 11), (19, 11)])
    px(d, 16, 14, PINK)
    px(d, 17, 14, PINK)
    px(d, 15, 16, OUTLINE)
    px(d, 18, 16, OUTLINE)
    rect(d, (11, 25, 14, 28), body, outline=OUTLINE)
    rect(d, (19, 25, 22, 28), body, outline=OUTLINE)
    draw_flag(d, flag, 19, 21)
    return im


def draw_leopard(flag, body=AMBER, spot=BROWN_DARK, belly=CREAM,
                 cheetah=False, winged=False):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    # Long graceful spotted tail
    poly(d, [(10, 23), (3, 22), (2, 16), (5, 15), (6, 20), (11, 21)], body, OUTLINE)
    px(d, 4, 18, spot)
    px(d, 6, 21, spot)
    if winged:
        poly(d, [(10, 15), (3, 10), (4, 16), (10, 19)], WHITE, OUTLINE)
        poly(d, [(23, 15), (29, 10), (28, 16), (22, 19)], WHITE, OUTLINE)
    # Sleek seated body
    ellipse(d, (10, 15, 23, 27), body, OUTLINE)
    ellipse(d, (14, 18, 19, 26), belly)
    for sx, sy in [(12, 19), (12, 23), (21, 19), (21, 23)]:
        px(d, sx, sy, spot)
    # Ears & head
    ellipse(d, (10, 5, 14, 10), body, OUTLINE)
    ellipse(d, (19, 5, 23, 10), body, OUTLINE)
    ellipse(d, (10, 7, 23, 18), body, OUTLINE)
    ellipse(d, (13, 13, 20, 17), belly)
    for sx, sy in [(14, 9), (19, 9), (11, 12), (22, 12)]:
        px(d, sx, sy, spot)
    face(d, [(13, 11), (19, 11)])
    if cheetah:
        # Signature black tear lines
        d.line([(13, 12), (14, 15)], fill=OUTLINE, width=1)
        d.line([(19, 12), (18, 15)], fill=OUTLINE, width=1)
    px(d, 16, 14, OUTLINE)
    px(d, 17, 14, OUTLINE)
    rect(d, (11, 25, 14, 28), body, outline=OUTLINE)
    rect(d, (19, 25, 22, 28), body, outline=OUTLINE)
    draw_flag(d, flag, 19, 21)
    return im


def draw_elephant(flag, body=GREY, ear=GREY_DARK, tusks=WHITE,
                  caparison=None, tilak=False):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    # Broad ears
    ellipse(d, (4, 8, 13, 20), ear, OUTLINE)
    ellipse(d, (20, 8, 29, 20), ear, OUTLINE)
    ellipse(d, (6, 10, 11, 18), body)
    ellipse(d, (22, 10, 27, 18), body)
    # Round body & legs
    ellipse(d, (9, 14, 24, 26), body, OUTLINE)
    if caparison:
        rect(d, (11, 15, 22, 20), caparison, outline=GOLD)
    rect(d, (10, 23, 14, 28), body, outline=OUTLINE)
    rect(d, (19, 23, 23, 28), body, outline=OUTLINE)
    # Head
    ellipse(d, (10, 6, 23, 19), body, OUTLINE)
    if tilak:
        rect(d, (16, 8, 17, 10), GOLD)
        px(d, 16, 11, CRIMSON)
    # Curled trunk
    poly(d, [(15, 14), (18, 14), (19, 22), (22, 23), (22, 21), (17, 21), (15, 18)],
         body, OUTLINE)
    # Ivory tusks
    poly(d, [(12, 15), (9, 19), (12, 19)], tusks, OUTLINE)
    poly(d, [(21, 15), (24, 19), (21, 19)], tusks, OUTLINE)
    face(d, [(13, 11), (19, 11)])
    draw_flag(d, flag, 5, 21)
    return im


def draw_bird(flag, body=SKY, wing=BLUE, belly=CREAM, head=None, beak=YELLOW,
              crest=None, mask=None, breast_spot=None, tail_color=None,
              fork_tail=False, long_tail=False, plumes=False):
    im, d = common_canvas()
    floor_shadow(d, 6, 26)
    head = head or body
    tail_color = tail_color or wing
    # Tail variations
    if plumes:
        # Bird-of-paradise / Monal radiant tail plumes
        poly(d, [(10, 18), (2, 13), (1, 19), (3, 25), (10, 24)], ORANGE, OUTLINE)
        d.line([(9, 20), (3, 16)], fill=YELLOW, width=1)
        d.line([(9, 22), (3, 21)], fill=CRIMSON, width=1)
    elif fork_tail:
        poly(d, [(9, 21), (2, 19), (6, 23), (2, 27), (10, 25)], tail_color, OUTLINE)
    elif long_tail:
        poly(d, [(10, 21), (2, 24), (3, 27), (12, 25)], tail_color, OUTLINE)
        d.line([(4, 25), (10, 23)], fill=WHITE, width=1)
    else:
        poly(d, [(9, 20), (3, 21), (6, 25), (11, 25)], tail_color, OUTLINE)
    # Plump body & head
    ellipse(d, (9, 11, 24, 26), body, OUTLINE)
    ellipse(d, (11, 6, 23, 17), head, OUTLINE)
    # Belly / breast
    poly(d, [(13, 16), (18, 15), (22, 18), (21, 25), (14, 25), (12, 21)], belly)
    if breast_spot:
        ellipse(d, (17, 17, 20, 20), breast_spot)
    # Wing
    poly(d, [(10, 15), (15, 13), (19, 18), (15, 22), (10, 20)], wing, OUTLINE)
    rect(d, (11, 16, 15, 17), belly)
    # Crest
    if crest:
        poly(d, [(13, 6), (14, 3), (17, 5), (19, 3), (20, 6)], crest, OUTLINE)
    # Mask / facial marking
    if mask == "necklace":
        # Chukar partridge crisp black cheek-to-throat ring
        d.line([(16, 13), (18, 15), (21, 14), (22, 11)], fill=OUTLINE, width=1)
    elif mask:
        rect(d, (16, 9, 21, 12), mask)
    # Beak
    poly(d, [(22, 10), (28, 12), (22, 14)], beak, OUTLINE)
    if mask in (OUTLINE, CHARCOAL, INK):
        px(d, 18, 10, GOLD)
        px(d, 19, 9, WHITE)
    else:
        face(d, [(18, 10)])
    # Feet
    rect(d, (13, 26, 14, 28), ORANGE_DARK)
    rect(d, (19, 26, 20, 28), ORANGE_DARK)
    draw_flag(d, flag, 21 if flag == "NP" else 18, 19 if flag == "NP" else 21)
    return im


def draw_wader(flag, body=WHITE, wing=CHARCOAL, neck=None, beak=CORAL, legs=CORAL,
               crown=None, curved_beak=False, pink_neck=False, ostrich=False):
    im, d = common_canvas()
    floor_shadow(d, 7, 25)
    neck = neck or body
    # Long legs
    rect(d, (13, 20, 14, 28), legs)
    rect(d, (18, 20, 19, 28), legs)
    rect(d, (12, 28, 15, 28), legs)
    rect(d, (17, 28, 20, 28), legs)
    # Body
    ellipse(d, (8, 14, 22, 22), body, OUTLINE)
    poly(d, [(9, 16), (15, 15), (18, 19), (11, 21)], wing, OUTLINE)
    # Graceful neck & head
    if pink_neck:
        # S-curved flamingo neck
        d.line([(18, 15), (21, 12), (18, 8), (21, 6)], fill=OUTLINE, width=4)
        d.line([(18, 15), (21, 12), (18, 8), (21, 6)], fill=neck, width=2)
        ellipse(d, (18, 4, 24, 9), neck, OUTLINE)
        poly(d, [(23, 6), (27, 8), (25, 10), (22, 8)], OUTLINE, OUTLINE)
        px(d, 24, 7, WHITE)
        face(d, [(21, 6)])
    else:
        rect(d, (17, 7, 20, 16), neck, outline=OUTLINE)
        ellipse(d, (15, 4, 23, 10), neck, OUTLINE)
        if crown == "gold":
            for cx, cy in [(15, 2), (17, 1), (19, 1), (21, 2)]:
                d.line([(18, 5), (cx, cy)], fill=GOLD, width=1)
                px(d, cx, cy, YELLOW)
        elif crown == "quills":
            for cx, cy in [(12, 3), (11, 6), (12, 8)]:
                d.line([(16, 6), (cx, cy)], fill=OUTLINE, width=1)
        if curved_beak:
            poly(d, [(22, 6), (28, 8), (29, 12), (27, 11), (22, 8)], beak, OUTLINE)
        elif ostrich:
            poly(d, [(22, 6), (26, 7), (22, 8)], YELLOW, OUTLINE)
        else:
            poly(d, [(22, 6), (29, 7), (22, 9)], beak, OUTLINE)
        face(d, [(19, 6)])
    draw_flag(d, flag, 4, 21)
    return im


def draw_owl_condor(flag, mode="owl"):
    im, d = common_canvas()
    floor_shadow(d, 6, 26)
    if mode == "owl":
        # Little Owl of Athena
        ellipse(d, (8, 10, 24, 27), SLATE_LIGHT, OUTLINE)
        poly(d, [(8, 13), (5, 20), (8, 25), (12, 22)], SLATE, OUTLINE)
        poly(d, [(24, 13), (27, 20), (24, 25), (20, 22)], SLATE, OUTLINE)
        ellipse(d, (10, 6, 22, 17), SLATE_LIGHT, OUTLINE)
        # Brows & big golden Athenian eyes
        ellipse(d, (11, 9, 15, 13), GOLD, OUTLINE)
        ellipse(d, (17, 9, 21, 13), GOLD, OUTLINE)
        px(d, 13, 11, OUTLINE)
        px(d, 19, 11, OUTLINE)
        px(d, 12, 10, WHITE)
        px(d, 18, 10, WHITE)
        poly(d, [(15, 13), (17, 13), (16, 16)], YELLOW, OUTLINE)
        # Olive sprig
        d.line([(6, 9), (9, 12)], fill=GREEN, width=1)
        px(d, 5, 8, GREEN)
        px(d, 7, 7, GREEN)
        rect(d, (12, 26, 14, 28), YELLOW)
        rect(d, (18, 26, 20, 28), YELLOW)
    else:
        # Andean Condor: dramatic black wings, white fluffy collar, pink bald head
        poly(d, [(9, 13), (2, 8), (3, 18), (9, 22)], CHARCOAL, OUTLINE)
        poly(d, [(23, 13), (30, 8), (29, 18), (23, 22)], CHARCOAL, OUTLINE)
        ellipse(d, (9, 12, 23, 26), CHARCOAL, OUTLINE)
        # White fluffy ruff
        ellipse(d, (11, 10, 21, 15), WHITE, OUTLINE)
        # Pink head & crest comb
        ellipse(d, (13, 5, 20, 11), PINK, OUTLINE)
        rect(d, (15, 3, 18, 5), CORAL, outline=OUTLINE)
        poly(d, [(19, 7), (24, 8), (22, 11), (19, 10)], CREAM, OUTLINE)
        face(d, [(17, 7)])
        rect(d, (12, 26, 14, 28), GREY_DARK)
        rect(d, (18, 26, 20, 28), GREY_DARK)
    draw_flag(d, flag, 18, 21)
    return im


def draw_special_bird(flag, kind="puffin"):
    im, d = common_canvas()
    floor_shadow(d, 6, 26)
    if kind == "swan":
        # Graceful white Mute Swan with orange bill
        ellipse(d, (6, 15, 24, 26), WHITE, OUTLINE)
        poly(d, [(7, 16), (13, 13), (17, 19), (9, 22)], ICE, OUTLINE)
        # S-curved neck
        d.line([(20, 18), (23, 14), (20, 9), (22, 6)], fill=OUTLINE, width=4)
        d.line([(20, 18), (23, 14), (20, 9), (22, 6)], fill=WHITE, width=2)
        ellipse(d, (19, 4, 25, 9), WHITE, OUTLINE)
        poly(d, [(24, 6), (29, 7), (24, 9)], ORANGE, OUTLINE)
        px(d, 24, 6, OUTLINE)
        face(d, [(22, 6)])
        draw_flag(d, flag, 9, 19)
    elif kind == "puffin":
        # Tuxedo Atlantic Puffin
        ellipse(d, (10, 11, 23, 26), CHARCOAL, OUTLINE)
        ellipse(d, (13, 14, 22, 25), WHITE)
        ellipse(d, (11, 5, 22, 15), CHARCOAL, OUTLINE)
        ellipse(d, (14, 7, 21, 14), ICE)
        # Iconic striped triangular puffin beak
        poly(d, [(20, 8), (28, 10), (26, 14), (20, 13)], ORANGE, OUTLINE)
        rect(d, (21, 9, 22, 12), YELLOW)
        rect(d, (23, 9, 23, 12), SLATE)
        face(d, [(17, 9)])
        rect(d, (12, 26, 15, 28), ORANGE, outline=OUTLINE)
        rect(d, (18, 26, 21, 28), ORANGE, outline=OUTLINE)
        draw_flag(d, flag, 4, 21)
    elif kind == "toucan":
        # Toco Toucan
        poly(d, [(9, 21), (3, 23), (5, 26), (11, 24)], CHARCOAL, OUTLINE)
        ellipse(d, (9, 12, 21, 26), CHARCOAL, OUTLINE)
        ellipse(d, (10, 6, 20, 16), CHARCOAL, OUTLINE)
        ellipse(d, (13, 9, 20, 19), WHITE)
        ellipse(d, (14, 15, 19, 19), YELLOW)
        # Giant bright orange toucan bill with black tip
        poly(d, [(19, 7), (29, 9), (30, 13), (26, 14), (19, 13)], ORANGE, OUTLINE)
        rect(d, (20, 8, 26, 9), YELLOW)
        rect(d, (28, 10, 29, 12), OUTLINE)
        px(d, 16, 10, SKY)
        face(d, [(16, 10)])
        rect(d, (12, 26, 14, 28), SKY)
        rect(d, (17, 26, 19, 28), SKY)
        draw_flag(d, flag, 18, 21)
    elif kind == "hornbill":
        # Great Hornbill of Kerala
        poly(d, [(9, 20), (2, 22), (4, 26), (11, 25)], WHITE, OUTLINE)
        rect(d, (5, 22, 7, 25), OUTLINE)
        ellipse(d, (9, 12, 22, 26), CHARCOAL, OUTLINE)
        rect(d, (12, 16, 18, 17), WHITE)
        ellipse(d, (11, 6, 21, 15), YELLOW, OUTLINE)
        rect(d, (15, 9, 20, 12), OUTLINE)
        # Huge curved yellow beak + golden casque on top
        poly(d, [(15, 4), (24, 5), (23, 8), (16, 7)], GOLD, OUTLINE)
        poly(d, [(20, 7), (30, 10), (28, 14), (20, 12)], YELLOW, OUTLINE)
        face(d, [(17, 10)])
        rect(d, (13, 26, 15, 28), SLATE)
        rect(d, (18, 26, 20, 28), SLATE)
        draw_flag(d, flag, 18, 21)
    return im


def draw_parrot(flag, body=SILVER, wing=GREY, head=SILVER, tail=CRIMSON,
                crown=None, belly=None):
    im, d = common_canvas()
    floor_shadow(d, 6, 26)
    belly = belly or body
    # Vivid tail
    poly(d, [(10, 21), (3, 24), (6, 28), (12, 25)], tail, OUTLINE)
    ellipse(d, (10, 11, 23, 26), body, OUTLINE)
    ellipse(d, (14, 15, 22, 24), belly)
    poly(d, [(10, 14), (16, 13), (18, 20), (11, 22)], wing, OUTLINE)
    ellipse(d, (11, 5, 22, 15), head, OUTLINE)
    if crown:
        rect(d, (13, 5, 20, 7), crown)
    # Curved parrot beak
    poly(d, [(21, 9), (26, 10), (25, 14), (21, 13)], CHARCOAL, OUTLINE)
    face(d, [(18, 9)])
    rect(d, (13, 26, 15, 28), GREY_DARK)
    rect(d, (18, 26, 20, 28), GREY_DARK)
    draw_flag(d, flag, 18, 21)
    return im


def draw_equine(flag, body=TAN, mane=BROWN_DARK, muzzle=SAND,
                zebra=False, donkey=False):
    im, d = common_canvas()
    floor_shadow(d, 4, 27)
    # Flowing tail
    poly(d, [(7, 17), (3, 21), (4, 25), (8, 21)], mane, OUTLINE)
    # Sturdy body & four legs
    ellipse(d, (6, 14, 22, 24), body, OUTLINE)
    for lx in (8, 12, 17, 20):
        rect(d, (lx, 22, lx + 2, 28), body, outline=OUTLINE)
        rect(d, (lx, 27, lx + 2, 28), OUTLINE)
    # Neck & head
    poly(d, [(17, 18), (19, 9), (24, 9), (23, 19)], body, OUTLINE)
    # Mane
    poly(d, [(17, 15), (17, 8), (20, 7), (20, 15)], mane, OUTLINE)
    # Ears (extra tall for Catalan donkey!)
    if donkey:
        poly(d, [(20, 8), (18, 2), (21, 3), (22, 8)], body, OUTLINE)
        poly(d, [(22, 8), (24, 2), (26, 3), (24, 8)], body, OUTLINE)
    else:
        poly(d, [(20, 8), (20, 4), (22, 7)], body, OUTLINE)
        poly(d, [(22, 8), (24, 4), (25, 8)], body, OUTLINE)
    # Head & muzzle
    poly(d, [(19, 7), (27, 8), (29, 12), (26, 14), (20, 12)], body, OUTLINE)
    poly(d, [(26, 9), (29, 11), (28, 13), (25, 13)], muzzle)
    if zebra:
        for sx in (9, 12, 15, 18):
            rect(d, (sx, 15, sx + 1, 22), OUTLINE)
        rect(d, (20, 10, 22, 11), OUTLINE)
        rect(d, (20, 13, 22, 14), OUTLINE)
    face(d, [(23, 9)])
    px(d, 28, 11, OUTLINE)
    draw_flag(d, flag, 9, 17)
    return im


def draw_antelope_deer(flag, body=TAN, belly=CREAM, horn_style="lyre",
                       spots=False, stripes=False, mask=None, antler=False,
                       moose=False):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    # Body & slender legs
    ellipse(d, (6, 15, 22, 24), body, OUTLINE)
    rect(d, (9, 20, 19, 23), belly)
    if spots:
        for sx, sy in [(9, 17), (12, 18), (15, 17), (18, 18), (11, 20)]:
            px(d, sx, sy, WHITE)
    if stripes:
        for sx in (10, 13, 16, 19):
            rect(d, (sx, 16, sx, 22), WHITE)
    for lx in (8, 11, 17, 20):
        rect(d, (lx, 22, lx + 1, 28), body, outline=OUTLINE)
    # Neck & head
    poly(d, [(18, 18), (20, 9), (24, 9), (23, 19)], body, OUTLINE)
    poly(d, [(19, 8), (27, 9), (28, 13), (22, 14), (19, 12)], body, OUTLINE)
    if mask:
        rect(d, (22, 10, 26, 12), mask)
    # Horns / Antlers
    if moose:
        # Broad palmate antlers
        poly(d, [(19, 8), (13, 4), (14, 2), (18, 4), (21, 7)], SAND, OUTLINE)
        poly(d, [(22, 8), (25, 3), (29, 3), (28, 6), (24, 8)], SAND, OUTLINE)
        # Moose bell under throat
        rect(d, (21, 14, 23, 16), BROWN_DARK)
    elif antler:
        # Branching reindeer antlers
        d.line([(20, 8), (16, 3), (14, 4)], fill=SAND, width=1)
        d.line([(17, 5), (18, 2)], fill=SAND, width=1)
        d.line([(22, 8), (26, 3), (28, 4)], fill=SAND, width=1)
        d.line([(25, 5), (24, 2)], fill=SAND, width=1)
        # Red festive harness collar
        rect(d, (19, 14, 23, 15), CRIMSON)
    elif horn_style == "scimitar":
        d.line([(20, 8), (17, 4), (12, 3), (9, 6)], fill=OUTLINE, width=2)
        d.line([(22, 8), (19, 4), (14, 3)], fill=CHARCOAL, width=1)
    else:
        d.line([(20, 8), (18, 4), (19, 2)], fill=OUTLINE, width=1)
        d.line([(22, 8), (24, 4), (23, 2)], fill=OUTLINE, width=1)
    face(d, [(23, 10)])
    px(d, 27, 11, OUTLINE)
    draw_flag(d, flag, 9, 17)
    return im


def draw_horned_beast(flag, body=SILVER, horn_color=SAND, horn_style="curl",
                      fluffy=False, bull=False, crest_gold=False,
                      white_socks=False):
    im, d = common_canvas()
    floor_shadow(d, 4, 28)
    # Sturdy body
    if fluffy:
        ellipse(d, (5, 14, 25, 25), body, OUTLINE)
        ellipse(d, (7, 12, 23, 22), body)
    else:
        ellipse(d, (6, 15, 24, 25), body, OUTLINE)
    # Legs
    leg_c = WHITE if white_socks else body
    for lx in (8, 12, 18, 21):
        rect(d, (lx, 23, lx + 2, 28), leg_c, outline=OUTLINE)
        rect(d, (lx, 27, lx + 2, 28), OUTLINE)
    # Head (front-3/4 charming look)
    ellipse(d, (10, 7, 23, 19), body, OUTLINE)
    ellipse(d, (13, 13, 20, 18), CREAM)
    # Horns
    if horn_style == "corkscrew":
        # Markhor upright V-spiral horns
        d.line([(12, 8), (9, 5), (10, 3), (7, 1)], fill=OUTLINE, width=2)
        d.line([(12, 8), (9, 5), (10, 3), (7, 1)], fill=horn_color, width=1)
        d.line([(21, 8), (24, 5), (23, 3), (26, 1)], fill=OUTLINE, width=2)
        d.line([(21, 8), (24, 5), (23, 3), (26, 1)], fill=horn_color, width=1)
    elif horn_style == "sweep":
        # Ibex / Goldhorn sweeping ridged horns + cute chin beard
        poly(d, [(13, 8), (9, 3), (4, 4), (5, 7), (11, 9)], horn_color, OUTLINE)
        poly(d, [(20, 8), (24, 3), (29, 4), (28, 7), (22, 9)], horn_color, OUTLINE)
        poly(d, [(15, 19), (16, 22), (18, 19)], SILVER, OUTLINE)
    elif horn_style == "lyre":
        # Fulani / Bull wide sweeping upward lyre horns
        poly(d, [(11, 10), (5, 8), (2, 2), (5, 3), (9, 7)], horn_color, OUTLINE)
        poly(d, [(22, 10), (28, 8), (31, 2), (28, 3), (24, 7)], horn_color, OUTLINE)
    elif horn_style == "hook":
        # Chamois small hooked horns + dark eye mask
        d.line([(13, 8), (12, 3), (10, 4)], fill=OUTLINE, width=2)
        d.line([(20, 8), (21, 3), (23, 4)], fill=OUTLINE, width=2)
        rect(d, (11, 10, 14, 13), BROWN_DARK)
        rect(d, (19, 10, 22, 13), BROWN_DARK)
    else:
        # Unmistakable sweeping ridged ram spiral horns
        poly(d, [(12, 8), (8, 5), (4, 8), (5, 14), (9, 15), (10, 12), (7, 11), (8, 8), (11, 9)],
             horn_color, OUTLINE)
        poly(d, [(21, 8), (25, 5), (29, 8), (28, 14), (24, 15), (23, 12), (26, 11), (25, 8), (22, 9)],
             horn_color, OUTLINE)
        px(d, 6, 9, BROWN_DARK)
        px(d, 27, 9, BROWN_DARK)
    if crest_gold:
        poly(d, [(13, 7), (16, 3), (20, 7)], GOLD, OUTLINE)
        px(d, 16, 5, CRIMSON)
    face(d, [(13, 11), (19, 11)])
    px(d, 15, 15, OUTLINE)
    px(d, 18, 15, OUTLINE)
    draw_flag(d, flag, 19, 20)
    return im


def draw_dragon(flag, body=CRIMSON, belly=GOLD, wing=CRIMSON_DARK,
                pearl=False):
    im, d = common_canvas()
    floor_shadow(d, 4, 27)
    # Curled dragon tail with spade tip
    poly(d, [(10, 22), (4, 22), (3, 17), (6, 16), (6, 20), (11, 20)], body, OUTLINE)
    px(d, 4, 15, belly)
    # Dramatic dorsal dragon wing (single crisp side-profile wing)
    poly(d, [(12, 16), (3, 7), (8, 8), (10, 10), (14, 13)], wing, OUTLINE)
    d.line([(11, 14), (6, 9)], fill=OUTLINE, width=1)
    # Body & scaly belly
    ellipse(d, (9, 14, 22, 26), body, OUTLINE)
    rect(d, (13, 17, 18, 24), belly)
    for y in (19, 21, 23):
        rect(d, (13, y, 18, y), body)
    # Neck & dragon snout
    poly(d, [(14, 15), (14, 8), (21, 7), (27, 9), (27, 12), (20, 13), (19, 16)],
         body, OUTLINE)
    # Gold horns & spine ridge
    d.line([(15, 7), (13, 4)], fill=GOLD, width=1)
    d.line([(18, 7), (17, 4)], fill=GOLD, width=1)
    px(d, 13, 11, GOLD)
    px(d, 12, 14, GOLD)
    face(d, [(19, 9)])
    px(d, 25, 10, OUTLINE)
    px(d, 26, 12, GOLD)
    # Feet
    rect(d, (11, 25, 14, 28), body, outline=OUTLINE)
    rect(d, (18, 25, 21, 28), body, outline=OUTLINE)
    if pearl:
        # Bhutanese Thunder Dragon glowing pearl in claw
        ellipse(d, (23, 16, 27, 20), CREAM, OUTLINE)
        px(d, 24, 17, WHITE)
    draw_flag(d, flag, 4, 21)
    return im


def draw_fox_small(flag, body=WHITE, belly=ICE, ear_inner=PINK,
                   big_ears=False, tufted=False, squirrel=False):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    # Big fluffy tail
    if squirrel:
        poly(d, [(11, 24), (3, 21), (2, 11), (6, 7), (11, 10), (9, 17), (12, 21)],
             body, OUTLINE)
        poly(d, [(4, 16), (5, 10), (8, 10), (7, 16)], belly)
    elif tufted:
        # Bobtail lynx
        poly(d, [(10, 22), (6, 20), (6, 23), (10, 24)], body, OUTLINE)
        px(d, 6, 20, OUTLINE)
    else:
        poly(d, [(10, 21), (4, 19), (3, 25), (7, 27), (12, 24)], body, OUTLINE)
        rect(d, (4, 22, 6, 25), belly)
    # Body
    ellipse(d, (11, 15, 24, 27), body, OUTLINE)
    ellipse(d, (14, 18, 21, 26), belly)
    # Ears
    if big_ears:
        poly(d, [(11, 10), (6, 2), (14, 7)], body, OUTLINE)
        poly(d, [(21, 10), (27, 2), (19, 7)], body, OUTLINE)
        poly(d, [(11, 9), (8, 4), (13, 8)], ear_inner)
        poly(d, [(21, 9), (25, 4), (20, 8)], ear_inner)
    else:
        poly(d, [(11, 10), (10, 4), (15, 8)], body, OUTLINE)
        poly(d, [(20, 8), (24, 4), (23, 10)], body, OUTLINE)
        if tufted:
            px(d, 10, 3, OUTLINE)
            px(d, 24, 3, OUTLINE)
        px(d, 12, 7, ear_inner)
        px(d, 22, 7, ear_inner)
    # Head
    ellipse(d, (10, 7, 24, 19), body, OUTLINE)
    ellipse(d, (14, 13, 20, 18), belly)
    face(d, [(14, 11), (20, 11)])
    px(d, 17, 14, OUTLINE)
    px(d, 16, 16, OUTLINE)
    px(d, 18, 16, OUTLINE)
    draw_flag(d, flag, 19, 21)
    return im


def draw_primate(flag, kind="gorilla"):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    if kind == "gorilla":
        # Mountain Gorilla with silverback saddle
        ellipse(d, (7, 12, 25, 27), CHARCOAL, OUTLINE)
        ellipse(d, (9, 13, 17, 21), SILVER)  # silverback shoulder
        poly(d, [(8, 16), (4, 23), (7, 27), (11, 23)], CHARCOAL, OUTLINE)
        poly(d, [(24, 16), (28, 23), (25, 27), (21, 23)], CHARCOAL, OUTLINE)
        ellipse(d, (11, 5, 22, 16), CHARCOAL, OUTLINE)
        ellipse(d, (12, 8, 21, 15), GREY_DARK)
        face(d, [(14, 10), (19, 10)], 13)
        draw_flag(d, flag, 18, 21)
    elif kind == "lemur":
        # Ring-tailed lemur!
        poly(d, [(11, 22), (4, 20), (3, 11), (6, 6), (9, 7), (7, 14), (7, 19), (12, 20)],
             WHITE, OUTLINE)
        for ry in (8, 11, 14, 17, 20):
            rect(d, (4, ry, 7, ry + 1), OUTLINE)
        ellipse(d, (11, 15, 23, 27), SILVER, OUTLINE)
        ellipse(d, (14, 18, 20, 26), WHITE)
        ellipse(d, (11, 6, 23, 17), WHITE, OUTLINE)
        # Cute ears & dark eye patches
        ellipse(d, (10, 6, 13, 10), WHITE, OUTLINE)
        ellipse(d, (21, 6, 24, 10), WHITE, OUTLINE)
        ellipse(d, (12, 9, 16, 13), OUTLINE)
        ellipse(d, (18, 9, 22, 13), OUTLINE)
        px(d, 14, 11, AMBER)
        px(d, 20, 11, AMBER)
        px(d, 13, 10, WHITE)
        px(d, 19, 10, WHITE)
        px(d, 17, 14, OUTLINE)
        draw_flag(d, flag, 19, 21)
    else:
        # Philippine Tarsier clinging to a twig with giant golden eyes & tiny paws
        rect(d, (3, 23, 29, 25), BROWN_DARK, outline=OUTLINE)
        ellipse(d, (11, 15, 21, 24), TAN, OUTLINE)
        ellipse(d, (13, 17, 19, 23), CREAM)
        ellipse(d, (6, 5, 12, 11), TAN, OUTLINE)
        ellipse(d, (20, 5, 26, 11), TAN, OUTLINE)
        px(d, 9, 8, PINK)
        px(d, 23, 8, PINK)
        ellipse(d, (9, 6, 23, 18), TAN, OUTLINE)
        ellipse(d, (10, 9, 15, 14), GOLD, OUTLINE)
        ellipse(d, (17, 9, 22, 14), GOLD, OUTLINE)
        rect(d, (12, 11, 13, 12), OUTLINE)
        rect(d, (19, 11, 20, 12), OUTLINE)
        px(d, 12, 10, WHITE)
        px(d, 19, 10, WHITE)
        px(d, 16, 15, BROWN_DARK)
        rect(d, (11, 22, 13, 25), SAND, outline=OUTLINE)
        rect(d, (19, 22, 21, 25), SAND, outline=OUTLINE)
        draw_flag(d, flag, 4, 18)
    return im


def draw_heavy_mammal(flag, kind="rhino"):
    im, d = common_canvas()
    floor_shadow(d, 4, 28)
    if kind == "rhino":
        # Armored Javan Rhinoceros
        ellipse(d, (5, 13, 22, 25), SLATE_LIGHT, OUTLINE)
        d.line([(12, 14), (12, 23)], fill=OUTLINE, width=1)
        d.line([(18, 14), (18, 23)], fill=OUTLINE, width=1)
        rect(d, (7, 23, 10, 28), SLATE_LIGHT, outline=OUTLINE)
        rect(d, (17, 23, 20, 28), SLATE_LIGHT, outline=OUTLINE)
        poly(d, [(19, 13), (27, 13), (29, 19), (25, 22), (19, 21)], SLATE_LIGHT, OUTLINE)
        poly(d, [(25, 14), (29, 8), (28, 15)], CREAM, OUTLINE)
        poly(d, [(20, 13), (20, 10), (22, 13)], SLATE, OUTLINE)
        face(d, [(23, 16)])
        draw_flag(d, flag, 7, 17)
    elif kind == "hippo":
        # Smiling Lake Tanganyika Hippo
        ellipse(d, (5, 14, 23, 25), LAVENDER, OUTLINE)
        rect(d, (8, 23, 11, 28), LAVENDER, outline=OUTLINE)
        rect(d, (18, 23, 21, 28), LAVENDER, outline=OUTLINE)
        ellipse(d, (16, 10, 29, 22), LAVENDER, OUTLINE)
        ellipse(d, (21, 14, 29, 21), "#B4A3BE", OUTLINE)
        ellipse(d, (18, 8, 21, 11), LAVENDER, OUTLINE)
        face(d, [(21, 13)])
        px(d, 25, 16, OUTLINE)
        px(d, 27, 16, OUTLINE)
        px(d, 24, 19, WHITE)
        px(d, 27, 19, WHITE)
        draw_flag(d, flag, 7, 17)
    elif kind == "tapir":
        # Malayan black-and-white saddle tapir with flexible snout & white-rimmed ear
        ellipse(d, (4, 13, 23, 24), CHARCOAL, OUTLINE)
        rect(d, (9, 14, 17, 23), WHITE)
        rect(d, (10, 13, 16, 13), OUTLINE)
        rect(d, (10, 24, 16, 24), OUTLINE)
        rect(d, (6, 22, 9, 28), CHARCOAL, outline=OUTLINE)
        rect(d, (18, 22, 21, 28), CHARCOAL, outline=OUTLINE)
        poly(d, [(19, 12), (26, 12), (29, 16), (29, 20), (26, 20), (25, 17), (19, 18)],
             CHARCOAL, OUTLINE)
        ellipse(d, (19, 9, 22, 12), CHARCOAL, OUTLINE)
        px(d, 20, 10, WHITE)
        px(d, 23, 14, WHITE)
        px(d, 24, 14, GOLD)
        draw_flag(d, flag, 10, 17)
    else:
        # Andean Llama with colorful ear tassels
        ellipse(d, (6, 16, 21, 25), CREAM, OUTLINE)
        rect(d, (8, 23, 10, 28), CREAM, outline=OUTLINE)
        rect(d, (17, 23, 19, 28), CREAM, outline=OUTLINE)
        rect(d, (16, 8, 21, 19), CREAM, outline=OUTLINE)
        poly(d, [(16, 8), (25, 9), (25, 13), (17, 13)], CREAM, OUTLINE)
        poly(d, [(16, 8), (15, 3), (18, 7)], CREAM, OUTLINE)
        poly(d, [(19, 8), (21, 3), (21, 8)], CREAM, OUTLINE)
        # Colorful Andean tassels + woven blanket
        px(d, 15, 5, CRIMSON)
        px(d, 21, 5, TURQUOISE)
        rect(d, (10, 17, 16, 21), CRIMSON, outline=GOLD)
        face(d, [(21, 10)])
        px(d, 24, 11, OUTLINE)
        draw_flag(d, flag, 6, 17)
    return im


def draw_giraffe(flag):
    im, d = common_canvas()
    floor_shadow(d, 6, 26)
    # Tall giraffe
    ellipse(d, (7, 16, 20, 24), GOLD, OUTLINE)
    for lx in (8, 11, 16, 18):
        rect(d, (lx, 22, lx + 1, 28), GOLD, outline=OUTLINE)
    poly(d, [(15, 18), (18, 6), (22, 6), (20, 19)], GOLD, OUTLINE)
    poly(d, [(18, 5), (26, 6), (26, 10), (19, 10)], GOLD, OUTLINE)
    # Ossicones
    rect(d, (19, 2, 19, 5), BROWN_DARK)
    rect(d, (21, 2, 21, 5), BROWN_DARK)
    px(d, 19, 2, OUTLINE)
    px(d, 21, 2, OUTLINE)
    # Chestnut patches
    for sx, sy in [(10, 18), (13, 20), (16, 18), (18, 14), (19, 10)]:
        rect(d, (sx, sy, sx + 1, sy + 1), BROWN)
    face(d, [(22, 7)])
    draw_flag(d, flag, 6, 18)
    return im


def draw_reptile(flag, kind="croc"):
    im, d = common_canvas()
    floor_shadow(d, 4, 28)
    if kind == "croc":
        # Friendly smiling Nile crocodile
        poly(d, [(3, 21), (8, 17), (19, 17), (29, 18), (29, 22), (18, 24), (7, 24)],
             GREEN, OUTLINE)
        rect(d, (10, 22, 22, 23), YELLOW)
        for sx in (6, 9, 12, 15):
            px(d, sx, 16, GREEN_DARK)
        # Raised eyes
        ellipse(d, (18, 14, 22, 18), GREEN, OUTLINE)
        face(d, [(20, 15)])
        # Cute little white teeth
        for tx in (23, 25, 27):
            px(d, tx, 21, WHITE)
        rect(d, (10, 24, 12, 27), GREEN_DARK, outline=OUTLINE)
        rect(d, (18, 24, 20, 27), GREEN_DARK, outline=OUTLINE)
        draw_flag(d, flag, 8, 17)
    elif kind == "chameleon":
        # Curled-tail vivid Panther Chameleon on a twig
        rect(d, (4, 23, 28, 25), BROWN, outline=OUTLINE)
        # Curled spiral tail
        ellipse(d, (5, 16, 12, 23), GREEN, OUTLINE)
        ellipse(d, (7, 18, 10, 21), TEAL)
        # Arched body
        ellipse(d, (10, 11, 24, 22), GREEN, OUTLINE)
        for sx in (13, 16, 19):
            rect(d, (sx, 12, sx + 1, 20), TURQUOISE)
        # Helmeted head & big round eye
        poly(d, [(20, 13), (23, 8), (27, 12), (26, 18), (21, 18)], GREEN, OUTLINE)
        ellipse(d, (22, 12, 26, 16), GOLD, OUTLINE)
        px(d, 24, 14, OUTLINE)
        px(d, 23, 13, WHITE)
        draw_flag(d, flag, 12, 18)
    else:
        # Sea / River Turtle
        scolor = TEAL if kind == "sea_turtle" else GREEN
        # Flippers / legs
        poly(d, [(6, 19), (3, 23), (8, 25), (11, 21)], MINT, OUTLINE)
        poly(d, [(20, 19), (25, 23), (21, 26), (17, 22)], MINT, OUTLINE)
        # Domed patterned shell
        ellipse(d, (6, 11, 23, 23), scolor, OUTLINE)
        ellipse(d, (9, 13, 20, 21), GOLD, OUTLINE)
        ellipse(d, (12, 15, 17, 19), scolor)
        # Smiling head
        ellipse(d, (21, 12, 29, 19), MINT, OUTLINE)
        face(d, [(25, 14)])
        px(d, 27, 17, OUTLINE)
        draw_flag(d, flag, 11, 16)
    return im


def draw_armored_small(flag, kind="pangolin"):
    im, d = common_canvas()
    floor_shadow(d, 5, 27)
    if kind == "pangolin":
        # Curled scaly ground pangolin
        poly(d, [(4, 21), (8, 13), (17, 11), (24, 15), (27, 20), (22, 25), (9, 25)],
             BROWN, OUTLINE)
        # Layered scales
        for sy in (14, 17, 20):
            for sx in range(8, 20, 3):
                rect(d, (sx, sy, sx + 1, sy + 1), TAN)
        # Cute tapering snout
        poly(d, [(22, 17), (29, 20), (24, 23)], TAN, OUTLINE)
        face(d, [(23, 18)])
        rect(d, (13, 24, 16, 27), BROWN_DARK, outline=OUTLINE)
        rect(d, (19, 24, 22, 27), BROWN_DARK, outline=OUTLINE)
        draw_flag(d, flag, 9, 19)
    else:
        # Ashanti Porcupine (Kotoko) with bold cream-and-black quills
        for qx, qy in [(4, 12), (6, 8), (10, 6), (14, 6), (18, 8), (4, 17)]:
            d.line([(14, 18), (qx, qy)], fill=OUTLINE, width=2)
            d.line([(14, 18), (qx, qy)], fill=CREAM, width=1)
        ellipse(d, (8, 13, 23, 25), BROWN_DARK, OUTLINE)
        ellipse(d, (18, 14, 27, 23), BROWN, OUTLINE)
        face(d, [(22, 17)])
        px(d, 27, 19, OUTLINE)
        rect(d, (11, 24, 14, 27), OUTLINE)
        rect(d, (18, 24, 21, 27), OUTLINE)
        draw_flag(d, flag, 10, 19)
    return im


def draw_aquatic_or_bee(flag, kind="cichlid"):
    im, d = common_canvas()
    floor_shadow(d, 6, 26)
    if kind == "cichlid":
        # Electric-blue & gold Lake Malawi Cichlid
        poly(d, [(9, 16), (3, 11), (4, 22)], SKY, OUTLINE)
        ellipse(d, (8, 10, 26, 23), SKY, OUTLINE)
        poly(d, [(11, 10), (16, 7), (22, 10)], YELLOW, OUTLINE)
        for sx in (13, 16, 19):
            rect(d, (sx, 11, sx + 1, 21), NAVY)
        rect(d, (10, 19, 22, 21), YELLOW)
        face(d, [(22, 14)])
        px(d, 26, 17, OUTLINE)
        draw_flag(d, flag, 10, 19)
    elif kind == "whale_shark":
        # Gentle polka-dot Visayan Whale Shark (Butanding)
        poly(d, [(8, 16), (2, 10), (5, 17), (3, 23)], SLATE, OUTLINE)
        poly(d, [(14, 11), (17, 6), (20, 11)], SLATE, OUTLINE)
        ellipse(d, (7, 11, 28, 23), SLATE, OUTLINE)
        rect(d, (10, 19, 26, 22), ICE)
        for sx, sy in [(11, 14), (14, 13), (17, 15), (20, 13), (15, 16), (22, 15)]:
            px(d, sx, sy, WHITE)
        face(d, [(24, 15)])
        d.line([(25, 19), (28, 19)], fill=OUTLINE, width=1)
        draw_flag(d, flag, 10, 19)
    else:
        # Bashkir wild golden honeybee!
        ellipse(d, (9, 6, 17, 15), ICE, OUTLINE)
        ellipse(d, (16, 6, 24, 15), ICE, OUTLINE)
        ellipse(d, (7, 12, 25, 24), YELLOW, OUTLINE)
        for sx in (11, 15, 19):
            rect(d, (sx, 13, sx + 1, 23), OUTLINE)
        poly(d, [(7, 17), (4, 18), (7, 19)], OUTLINE)
        # Cute antennae
        d.line([(22, 13), (25, 9)], fill=OUTLINE, width=1)
        d.line([(24, 14), (28, 11)], fill=OUTLINE, width=1)
        face(d, [(22, 16)])
        draw_flag(d, flag, 9, 19)
    return im


# ---------------------------------------------------------------------------
# All 94 Extended Playground Mascots (37 Studio + 54 MMS 0.11 + 3 Curated 0.12)
# ---------------------------------------------------------------------------

MASCOTS = {
    # --- 37 Studio Languages ---
    "polish": (lambda: draw_eagle("PL", body=WHITE, wing=ICE, beak=GOLD, crown=True),
               "Polish — crowned white eagle with Poland flag badge"),
    "dutch": (lambda: draw_lion("NL", body=ORANGE, mane=ORANGE_DARK, belly=CREAM),
              "Dutch — royal orange lion with Netherlands flag badge"),
    "tamil": (lambda: draw_elephant("IN", body=GREY, ear=GREY_DARK, tilak=True, caparison=CRIMSON),
              "Tamil — temple elephant with India flag badge"),
    "bengali": (lambda: draw_tiger("BD", body=ORANGE, belly=WHITE),
                "Bengali — Royal Bengal tiger with Bangladesh flag badge"),
    "telugu": (lambda: draw_bird("IN", body=TURQUOISE, wing=BLUE, belly=TAN, head=SKY, beak=CHARCOAL),
               "Telugu — Indian roller (Pala Pitta) with India flag badge"),
    "ukrainian": (lambda: draw_wader("UA", body=WHITE, wing=CHARCOAL, beak=CRIMSON, legs=CRIMSON),
                  "Ukrainian — white stork (Leleka) with Ukraine flag badge"),
    "greek": (lambda: draw_owl_condor("GR", mode="owl"),
              "Greek — Little Owl of Athena with Greece flag badge"),
    "marathi": (lambda: draw_fox_small("IN", body=MAROON, belly=CREAM, ear_inner=TAN, squirrel=True),
                "Marathi — Indian giant squirrel (Shekru) with India flag badge"),
    "korean": (lambda: draw_tiger("KR", body=WHITE, stripe=CHARCOAL, belly=ICE, eye_ring=SKY),
               "Korean — white tiger (Baekho) with South Korea flag badge"),
    "swedish": (lambda: draw_antelope_deer("SE", body=BROWN, belly=TAN, moose=True),
                "Swedish — Nordic moose (Älg) with Sweden flag badge"),
    "urdu": (lambda: draw_horned_beast("PK", body=SAND, horn_color=BROWN_DARK, horn_style="corkscrew"),
             "Urdu — Markhor with Pakistan flag badge"),
    "persian": (lambda: draw_leopard("IR", body=GOLD, spot=OUTLINE, belly=CREAM, cheetah=True),
                "Persian — Asiatic cheetah with Iran flag badge"),
    "afrikaans": (lambda: draw_antelope_deer("ZA", body=TAN, belly=WHITE, mask=WHITE),
                  "Afrikaans — Springbok with South Africa flag badge"),
    "hungarian": (lambda: draw_eagle("HU", body=BROWN, wing=BROWN_DARK, head=TAN, beak=GOLD, crown=True),
                  "Hungarian — crowned Turul falcon with Hungary flag badge"),
    "latvian": (lambda: draw_bird("LV", body=SILVER, wing=CHARCOAL, belly=WHITE, head=WHITE, beak=CHARCOAL, long_tail=True, breast_spot=OUTLINE),
                "Latvian — white wagtail with Latvia flag badge"),
    "albanian": (lambda: draw_eagle("AL", body=CHARCOAL, wing=INK, head=CHARCOAL, beak=GOLD),
                 "Albanian — golden eagle with Albania flag badge"),
    "finnish": (lambda: draw_antelope_deer("FI", body=SILVER, belly=WHITE, antler=True),
                "Finnish — Arctic reindeer with Finland flag badge"),
    "malayalam": (lambda: draw_special_bird("IN", kind="hornbill"),
                  "Malayalam — Great Hornbill with India flag badge"),
    "danish": (lambda: draw_special_bird("DK", kind="swan"),
               "Danish — Mute Swan with Denmark flag badge"),
    "kannada": (lambda: draw_horned_beast("IN", body=BROWN_DARK, horn_color=CREAM, horn_style="lyre", white_socks=True),
                "Kannada — Indian gaur with India flag badge"),
    "gujarati": (lambda: draw_lion("IN", body=GOLD, mane=BROWN_DARK, belly=CREAM),
                 "Gujarati — Gir Asiatic lion with India flag badge"),
    "slovenian": (lambda: draw_horned_beast("SI", body=ICE, horn_color=GOLD, horn_style="sweep"),
                  "Slovenian — Triglav Goldenhorn ibex (Zlatorog) with Slovenia flag badge"),
    "sinhala": (lambda: draw_leopard("LK", body=AMBER, spot=BROWN_DARK, belly=CREAM),
                "Sinhala — Sri Lankan leopard with Sri Lanka flag badge"),
    "basque": (lambda: draw_equine("EU_BQ", body=BROWN_DARK, mane=OUTLINE, muzzle=BROWN),
               "Basque — Pottoka mountain pony with Ikurriña flag badge"),
    "bulgarian": (lambda: draw_fox_small("BG", body=SAND, belly=CREAM, tufted=True),
                  "Bulgarian — Balkan lynx with Bulgaria flag badge"),
    "catalan": (lambda: draw_equine("CA_ES", body=CHARCOAL, mane=OUTLINE, muzzle=CREAM, donkey=True),
                "Catalan — Catalan donkey (Ruc Català) with Senyera badge"),
    "estonian": (lambda: draw_bird("EE", body=NAVY, wing=CHARCOAL, belly=WHITE, head=NAVY, beak=CHARCOAL, breast_spot=CRIMSON, fork_tail=True),
                 "Estonian — barn swallow with Estonia flag badge"),
    "kazakh": (lambda: draw_equine("KZ", body=GOLD, mane=BROWN_DARK, muzzle=CREAM),
               "Kazakh — steppe horse with Kazakhstan flag badge"),
    "swahili": (lambda: draw_giraffe("CD"),
                "Swahili — East African giraffe with DRC flag badge"),
    "norwegian": (lambda: draw_special_bird("NO", kind="puffin"),
                  "Norwegian — Atlantic puffin with Norway flag badge"),
    "slovak": (lambda: draw_horned_beast("SK", body=TAN, horn_color=OUTLINE, horn_style="hook"),
               "Slovak — Tatra chamois with Slovakia flag badge"),
    "armenian": (lambda: draw_horned_beast("AM", body=BROWN, horn_color=TAN, horn_style="curl"),
                 "Armenian — Armenian mouflon with Armenia flag badge"),
    "tatar": (lambda: draw_leopard("TT_RU", body=WHITE, spot=SLATE, belly=ICE, winged=True),
              "Tatar — winged snow leopard (Aq Bars) with Tatarstan flag badge"),
    "icelandic": (lambda: draw_fox_small("IS", body=WHITE, belly=ICE, ear_inner=PINK),
                  "Icelandic — snowy Arctic fox with Iceland flag badge"),
    "luxembourgish": (lambda: draw_bird("LU", body=OLIVE, wing=GREEN_DARK, belly=CREAM, head=OLIVE, crest=GOLD, beak=CHARCOAL),
                      "Luxembourgish — Goldcrest songbird with Luxembourg flag badge"),
    "kurdish": (lambda: draw_bird("KU", body=SAND, wing=TAN, belly=CREAM, head=GREY, beak=CORAL, mask="necklace"),
                "Kurdish — Zagros chukar partridge with Kurdish sun flag badge"),
    "welsh": (lambda: draw_dragon("CY_GB", body=CRIMSON, belly=GOLD, wing=CRIMSON_DARK),
              "Welsh — Red Dragon (Y Ddraig Goch) with Wales flag badge"),

    # --- 54 MMS 0.11.0 Languages ---
    "malay": (lambda: draw_heavy_mammal("MY", kind="tapir"),
              "Malay — Malayan tapir with Malaysia flag badge"),
    "tagalog": (lambda: draw_eagle("PH", body=BROWN, wing=BROWN_DARK, head=CREAM, beak=SLATE, spiky_crest=True),
                "Tagalog — Philippine eagle with Philippines flag badge"),
    "javanese": (lambda: draw_heavy_mammal("ID", kind="rhino"),
                 "Javanese — Javan rhinoceros with Indonesia flag badge"),
    "sundanese": (lambda: draw_eagle("ID", body=RUST, wing=BROWN_DARK, head=TAN, beak=GOLD, spiky_crest=True),
                  "Sundanese — Javan hawk-eagle with Indonesia flag badge"),
    "cebuano": (lambda: draw_primate("PH", kind="tarsier"),
                "Cebuano — Philippine tarsier with Philippines flag badge"),
    "burmese": (lambda: draw_reptile("MM", kind="river_turtle"),
                "Burmese — Burmese roofed turtle with Myanmar flag badge"),
    "khmer": (lambda: draw_wader("KH", body=SLATE, wing=CHARCOAL, beak=GREY, legs=CORAL, curved_beak=True),
              "Khmer — Giant Ibis with Cambodia flag badge"),
    "lao": (lambda: draw_elephant("LA", body=CREAM, ear=SAND, caparison=CRIMSON),
            "Lao — royal white elephant with Laos flag badge"),
    "mongolian": (lambda: draw_equine("MN", body=SAND, mane=BROWN_DARK, muzzle=WHITE),
                  "Mongolian — Przewalski's wild horse (Takhi) with Mongolia flag badge"),
    "tibetan": (lambda: draw_lion("TB", body=WHITE, mane=TURQUOISE, belly=ICE, nose=SKY, tail_tuft=TURQUOISE),
                "Tibetan — Snow Lion (Sengge) with Himalayan badge"),
    "azerbaijani": (lambda: draw_equine("AZ", body=RUST, mane=BROWN_DARK, muzzle=TAN),
                    "Azerbaijani — Karabakh horse with Azerbaijan flag badge"),
    "tajik": (lambda: draw_horned_beast("TJ", body=SAND, horn_color=CREAM, horn_style="curl"),
              "Tajik — Marco Polo sheep with Tajikistan flag badge"),
    "kyrgyz": (lambda: draw_leopard("KG", body=SILVER, spot=SLATE, belly=WHITE),
               "Kyrgyz — Snow leopard (Ilbirs) with Kyrgyzstan flag badge"),
    "bashkir": (lambda: draw_aquatic_or_bee("BA_RU", kind="bee"),
                "Bashkir — Burzyan wild honeybee with Bashkortostan flag badge"),
    "chuvash": (lambda: draw_bird("CV_RU", body=TAN, wing=SKY, belly=CREAM, head=PINK, beak=CHARCOAL),
                "Chuvash — Eurasian jay with Chuvashia flag badge"),
    "yoruba": (lambda: draw_parrot("NG", body=SILVER, wing=GREY_DARK, head=SILVER, tail=CRIMSON),
               "Yoruba — African Grey parrot with Nigeria flag badge"),
    "hausa": (lambda: draw_antelope_deer("NG", body=RUST, belly=WHITE, mask=WHITE),
              "Hausa — Sahel Dama gazelle with Nigeria flag badge"),
    "somali": (lambda: draw_wader("SO", body=CHARCOAL, wing=WHITE, neck=SLATE_LIGHT, legs=SLATE_LIGHT, ostrich=True),
               "Somali — Somali ostrich with Somalia flag badge"),
    "oromo": (lambda: draw_fox_small("ET", body=RUST, belly=WHITE, ear_inner=CREAM),
              "Oromo — Ethiopian wolf with Ethiopia flag badge"),
    "kinyarwanda": (lambda: draw_primate("RW", kind="gorilla"),
                    "Kinyarwanda — mountain gorilla with Rwanda flag badge"),
    "kirundi": (lambda: draw_heavy_mammal("BI", kind="hippo"),
                "Kirundi — Lake Tanganyika hippo with Burundi flag badge"),
    "malagasy": (lambda: draw_primate("MG", kind="lemur"),
                 "Malagasy — ring-tailed lemur with Madagascar flag badge"),
    "chichewa": (lambda: draw_aquatic_or_bee("MW", kind="cichlid"),
                 "Chichewa — Lake Malawi cichlid with Malawi flag badge"),
    "shona": (lambda: draw_antelope_deer("ZW", body=CHARCOAL, belly=WHITE, horn_style="scimitar", mask=WHITE),
              "Shona — sable antelope with Zimbabwe flag badge"),
    "luganda": (lambda: draw_wader("UG", body=SILVER, wing=CHARCOAL, neck=SILVER, beak=CHARCOAL, legs=CHARCOAL, crown="gold"),
                "Luganda — Grey Crowned Crane with Uganda flag badge"),
    "tsonga": (lambda: draw_armored_small("ZA", kind="pangolin"),
               "Tsonga — ground pangolin with South Africa flag badge"),
    "kikuyu": (lambda: draw_equine("KE", body=WHITE, mane=OUTLINE, muzzle=CHARCOAL, zebra=True),
               "Kikuyu — plains zebra with Kenya flag badge"),
    "bemba": (lambda: draw_eagle("ZM", body=BROWN, wing=CHARCOAL, head=WHITE, beak=GOLD),
              "Bemba — African Fish Eagle with Zambia flag badge"),
    "ewe": (lambda: draw_bird("GH", body=YELLOW, wing=OLIVE, belly=GOLD, head=YELLOW, mask=OUTLINE, beak=CHARCOAL),
            "Ewe — golden weaverbird with Ghana flag badge"),
    "akan": (lambda: draw_armored_small("GH", kind="porcupine"),
             "Akan — Ashanti porcupine (Kotoko) with Ghana flag badge"),
    "fon": (lambda: draw_reptile("BJ", kind="chameleon"),
            "Fon — panther chameleon with Benin flag badge"),
    "bambara": (lambda: draw_fox_small("ML", body=SAND, belly=CREAM, ear_inner=PINK, big_ears=True),
                "Bambara — Sahel fennec fox with Mali flag badge"),
    "dyula": (lambda: draw_elephant("CI", body=SLATE_LIGHT, ear=SLATE, tusks=WHITE),
              "Dyula — African forest elephant with Côte d'Ivoire flag badge"),
    "mossi": (lambda: draw_equine("BF", body=WHITE, mane=SILVER, muzzle=ICE),
              "Mossi — Yennenga white stallion with Burkina Faso flag badge"),
    "fula": (lambda: draw_horned_beast("SN", body=SAND, horn_color=WHITE, horn_style="lyre"),
             "Fula — Fulani longhorn zebu with Senegal flag badge"),
    "acholi": (lambda: draw_reptile("UG", kind="croc"),
               "Acholi — Nile crocodile with Uganda flag badge"),
    "ateso": (lambda: draw_wader("UG", body=ICE, wing=CHARCOAL, neck=ICE, beak=ORANGE, legs=CHARCOAL, crown="quills"),
              "Ateso — Secretarybird with Uganda flag badge"),
    "sango": (lambda: draw_antelope_deer("CF", body=RUST, belly=TAN, stripes=True),
              "Sango — striped lowland bongo with CAR flag badge"),
    "haitian": (lambda: draw_bird("HT", body=GREEN, wing=TEAL, belly=CRIMSON, head=GREEN_DARK, beak=YELLOW),
                "Haitian Creole — Hispaniolan trogon with Haiti flag badge"),
    "guarani": (lambda: draw_special_bird("PY", kind="toucan"),
                "Guaraní — Toco toucan (Tukã) with Paraguay flag badge"),
    "quechua_bo": (lambda: draw_owl_condor("BO", mode="condor"),
                   "Quechua (Bolivia) — Andean condor with Bolivia flag badge"),
    "quechua_pe": (lambda: draw_heavy_mammal("PE", kind="llama"),
                   "Quechua (Peru) — Andean llama with Peru flag badge"),
    "aymara": (lambda: draw_wader("BO", body=CORAL, wing=PINK, neck=CORAL, legs=CORAL, pink_neck=True),
               "Aymara — Andean flamingo with Bolivia flag badge"),
    "tokpisin": (lambda: draw_bird("PG", body=BROWN, wing=RUST, belly=GOLD, head=YELLOW, crest=GREEN, beak=SKY, plumes=True),
                 "Tok Pisin — Raggiana bird-of-paradise with PNG flag badge"),
    "fijian": (lambda: draw_parrot("FJ", body=CRIMSON, wing=GREEN, head=CRIMSON, tail=GREEN, crown=VIOLET, belly=CRIMSON),
               "Fijian — Collared Lory (Kula) with Fiji flag badge"),
    "samoan": (lambda: draw_reptile("WS", kind="sea_turtle"),
               "Samoan — Pacific green sea turtle (Laumei) with Samoa flag badge"),
    "ilocano": (lambda: draw_antelope_deer("PH", body=BROWN, belly=CREAM, spots=True),
                "Ilocano — Philippine spotted deer with Philippines flag badge"),
    "waray": (lambda: draw_aquatic_or_bee("PH", kind="whale_shark"),
              "Waray — Visayan whale shark (Butanding) with Philippines flag badge"),
    "bikol": (lambda: draw_bird("PH", body=BLUE, wing=NAVY, belly=ORANGE, head=SKY, beak=ORANGE_DARK),
              "Central Bikol — Bicol kingfisher with Philippines flag badge"),
    "hiligaynon": (lambda: draw_bird("PH", body=SILVER, wing=GREY_DARK, belly=WHITE, head=SILVER, breast_spot=CRIMSON, beak=CHARCOAL),
                   "Hiligaynon — bleeding-heart dove with Philippines flag badge"),
    "minangkabau": (lambda: draw_tiger("ID", body=RUST, stripe=OUTLINE, belly=CREAM),
                    "Minangkabau — Sumatran tiger with Indonesia flag badge"),
    "acehnese": (lambda: draw_elephant("ID", body=BROWN, ear=BROWN_DARK, tusks=CREAM),
                 "Acehnese — Sumatran elephant with Indonesia flag badge"),
    "balinese": (lambda: draw_bird("ID", body=WHITE, wing=ICE, belly=WHITE, head=WHITE, mask=SKY, crest=WHITE, beak=GOLD),
                 "Balinese — Bali myna (Jalak Bali) with Indonesia flag badge"),
    "madurese": (lambda: draw_horned_beast("ID", body=RUST, horn_color=CREAM, horn_style="lyre", crest_gold=True),
                 "Madurese — Madura racing bull with Indonesia flag badge"),

    # --- 3 Curated 0.12.0 Languages ---
    "mms_new": (lambda: draw_bird("NP", body=BLUE, wing=TEAL, belly=GREEN, head=GREEN, crest=GOLD, beak=YELLOW, plumes=True),
                "Newari (Nepal Bhasa) — Himalayan Monal (Danphe) with Nepal double-pennon flag"),
    "mms_dzo": (lambda: draw_dragon("BT", body=WHITE, belly=GOLD, wing=ICE, pearl=True),
                "Dzongkha — Bhutanese Thunder Dragon (Druk) with Bhutan flag badge"),
    "mms_fao": (lambda: draw_horned_beast("FO", body=CREAM, horn_color=TAN, horn_style="curl", fluffy=True),
                "Faroese — Faroese sheep ram (Veðrur) with Faroe Islands flag badge"),
}


def render_tile(sprite):
    sprite = sprite.resize((SIZE, SIZE), Image.Resampling.NEAREST)
    out = Image.new("RGB", (SIZE, SIZE), BG)
    bgd = ImageDraw.Draw(out)
    for pos in range(0, SIZE, 16):
        color = GRID_BOLD if pos % 64 == 0 else GRID
        bgd.line((pos, 0, pos, SIZE - 1), fill=color, width=1)
        bgd.line((0, pos, SIZE - 1, pos), fill=color, width=1)
    out.paste(sprite.convert("RGB"), mask=sprite.getchannel("A"))
    return out


def save_png(tile, filename, description):
    info = PngImagePlugin.PngInfo()
    info.add_text("Title", description)
    info.add_text("Style", "32x32 logical pixel art; 8x nearest-neighbor; Saanotts palette")
    info.add_text("Generator", "web/assets/mascots/generate_extended_mascots.py")
    tile.save(HERE / filename, format="PNG", compress_level=6, pnginfo=info)


def build_contact_sheet(tiles, out_path):
    cols = 10
    cell = 136
    pad = 8
    label_h = 18
    rows = (len(tiles) + cols - 1) // cols
    w = cols * cell + pad * 2
    h = rows * (cell + label_h) + pad * 2
    sheet = Image.new("RGB", (w, h), "#F2EFE9")
    sd = ImageDraw.Draw(sheet)
    for idx, (group, tile) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * cell
        y0 = pad + r * (cell + label_h)
        thumb = tile.resize((128, 128), Image.Resampling.NEAREST)
        sheet.paste(thumb, (x0 + 4, y0))
        sd.rectangle((x0 + 4, y0, x0 + 131, y0 + 127), outline="#D5D0C8")
        sd.text((x0 + 6, y0 + 130), group, fill="#252525")
    sheet.save(out_path, format="PNG", optimize=True)


def main():
    assert len(MASCOTS) == 94, f"Expected 94 mascots, got {len(MASCOTS)}"
    tiles = []
    total_bytes = 0
    for group, (builder, desc) in MASCOTS.items():
        tile = render_tile(builder())
        fname = f"{group}.png"
        save_png(tile, fname, desc)
        total_bytes += (HERE / fname).stat().st_size
        tiles.append((group, tile))
    sheet_path = Path("/mnt/wd_data/rel0120_stage/mascots_contact_sheet.png")
    build_contact_sheet(tiles, sheet_path)
    print(f"Generated {len(tiles)} mascots ({total_bytes / 1024:.1f} KB total) + contact sheet at {sheet_path}")


if __name__ == "__main__":
    main()
