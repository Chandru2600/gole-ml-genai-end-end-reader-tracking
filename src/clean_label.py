"""Clean parcel-label artwork (V2 print-test design).

Consistent-size official-font Gole glyphs in a bordered strip, black
header bar, fictional ship-to/weight/service details, scannable Code128
barcode (no human-readable tracking digits, so the number can only be
read from the Gole glyphs). Used for the printable 120-label PDF and as
the base artwork for the photorealistic parcel simulations.

Glyphs come only from labels.font_glyph (official GoleStandard PUA font
via the npm package); no glyph shapes are drawn or generated here.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from common import gole_pairs_for_id  # noqa: E402
from labels import barcode_image, font_glyph, FONT, FONTB  # noqa: E402

COMPANIES = ["NORTHLINE", "SWIFTKART", "DECCAN PARCEL", "LOTUS FREIGHT",
             "ASTRASHIP", "NORTHBRIDGE", "KAVERI COURIERS", "MALABAR POST"]
SERVICES = ["GROUND", "EXPRESS", "PRIORITY", "ECONOMY", "AIR FREIGHT",
            "SAME DAY", "REGIONAL", "SURFACE"]
HUBS = ["Juniper Sorting Hub", "Willow Sorting Hub", "Cedar Sorting Hub",
        "Maple Sorting Hub", "Birch Sorting Hub", "Peepal Sorting Hub",
        "Neem Sorting Hub", "Rain Tree Hub", "Gulmohar Sorting Hub",
        "Tamarind Sorting Hub"]
NAMES = ["A. Sharma", "R. Iyer", "K. Patel", "M. Khan", "S. Reddy",
         "P. Nair", "D. Bose", "V. Kulkarni", "L. Fernandes", "T. Joseph"]
STREETS = ["14 MG Road", "221 Lake View Layout", "9 Industrial Estate",
           "77 Station Road", "5 Temple Street", "310 Ring Road",
           "42 Canal Bank Road", "8 Market Square"]
CITIES = ["Bengaluru 560001", "Pune 411001", "Hyderabad 500001",
          "Chennai 600001", "Hubballi 580020", "Mysuru 570001",
          "Kochi 682001", "Indore 452001"]


def _font(path, size):
    return ImageFont.truetype(path, size)


def render_clean_label(tracking, rng, label_id="G-001", size=(1200, 760)):
    """Render one clean label. Returns (PIL RGB image, meta dict).
    All shipping details are fictional and drawn from rng."""
    W, H = size
    sx, sy = W / 1200, H / 760
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    company = rng.choice(COMPANIES)
    service = rng.choice(SERVICES)
    hub = rng.choice(HUBS)
    name = rng.choice(NAMES)
    street = rng.choice(STREETS)
    city = rng.choice(CITIES)
    weight = round(rng.uniform(0.2, 12.0), 1)
    pieces = rng.randint(1, 4)
    zone = f"{rng.choice('NSEWC')}-{rng.randint(1, 24):02d}"
    bay = rng.randint(1, 40)

    def X(v):
        return int(v * sx)

    def Y(v):
        return int(v * sy)

    # outer border + header bar
    d.rectangle([X(6), Y(6), X(1194), Y(754)], outline=(0, 0, 0),
                width=max(2, X(3)))
    d.rectangle([X(6), Y(6), X(1194), Y(86)], fill=(0, 0, 0))
    d.text((X(36), Y(28)), f"{company}  /  {service}",
           font=_font(FONTB, Y(38)), fill=(255, 255, 255))
    id_font = _font(FONTB, Y(38))
    tw = d.textlength(label_id, font=id_font)
    d.text((X(1164) - tw, Y(28)), label_id, font=id_font,
           fill=(255, 255, 255))

    # ship-to block
    d.text((X(36), Y(112)), "SHIP TO  •  HUB TRANSFER",
           font=_font(FONTB, Y(24)), fill=(0, 0, 0))
    d.text((X(36), Y(146)), hub, font=_font(FONTB, Y(46)),
           fill=(0, 0, 0))
    d.text((X(36), Y(204)), f"{name}, {street}",
           font=_font(FONT, Y(30)), fill=(30, 30, 30))
    d.text((X(36), Y(242)), f"Bay {bay:02d}, Example Park / {city}",
           font=_font(FONT, Y(30)), fill=(30, 30, 30))
    zone_font = _font(FONTB, Y(58))
    tw = d.textlength(zone, font=zone_font)
    d.text((X(1164) - tw, Y(140)), zone, font=zone_font, fill=(0, 0, 0))
    wtext = f"{weight:.1f} kg  •  {pieces} pc"
    wfont = _font(FONT, Y(28))
    d.text((X(1164) - d.textlength(wtext, font=wfont), Y(212)), wtext,
           font=wfont, fill=(30, 30, 30))

    # Gole strip: bordered, consistent glyph size within the label
    pairs = gole_pairs_for_id(tracking)
    n = len(pairs)
    d.text((X(36), Y(302)), "GOLE TRACKING ID",
           font=_font(FONTB, Y(26)), fill=(0, 0, 0))
    strip = [X(36), Y(342), X(1164), Y(542)]
    d.rectangle(strip, outline=(0, 0, 0), width=max(2, X(4)))
    cell = min(Y(168), (strip[2] - strip[0] - X(80)) // max(n, 1))
    gw = cell * n
    gx = strip[0] + (strip[2] - strip[0] - gw) // 2
    gy = strip[1] + (strip[3] - strip[1] - cell) // 2
    boxes = []
    for i, pair in enumerate(pairs):
        glyph, mask = font_glyph(pair, cell)
        x = gx + i * cell
        img.paste(glyph, (x, gy), mask)
        boxes.append({"pair": pair, "x": x, "y": gy, "w": cell, "h": cell})

    # barcode (scannable Code128, no human-readable digits)
    bc = barcode_image(tracking, width=X(560), height=Y(104))
    bx = (W - bc.width) // 2
    img.paste(bc, (bx, Y(578)))

    d.text((X(36), Y(706)), "DRAFT  •  TEST CONSIGNMENT  /  "
           "NOT FOR SHIPPING", font=_font(FONTB, Y(22)), fill=(0, 0, 0))
    foot = "Fictional data"
    tw = d.textlength(foot, font=_font(FONT, Y(22)))
    d.text((X(1164) - tw, Y(706)), foot, font=_font(FONT, Y(22)),
           fill=(60, 60, 60))
    meta = {"label_id": label_id, "tracking_number": tracking,
            "pairs": pairs, "company": company, "service": service,
            "hub": hub, "zone": zone, "weight_kg": weight,
            "name": name, "street": street, "city": city,
            "pieces": pieces, "bay": bay,
            "gole_region": {"x": strip[0], "y": strip[1],
                            "w": strip[2] - strip[0],
                            "h": strip[3] - strip[1]},
            "digit_boxes": boxes}
    return img, meta
