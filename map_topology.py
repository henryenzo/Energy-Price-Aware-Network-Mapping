"""
    Draws the nobel-eu physical topology on a map of Europe, with the same look as map_placement.py,
    to replace the SNDlib picture of the paper (whose city names are too small once printed).

    The figure is drawn directly at its printed size, one column of the IEEEtran two-column format
    (\\columnwidth = 252pt = 3.5in), so that the city names have the size of the text of the article
    (Times, 10pt). It must therefore be included with width=\\columnwidth to keep that size.

    Links come from test_models.json, city positions and country outlines from map_placement.py.
    Each country is colored after the bidding zone of its cities, with the colors of the energy price plot (trace_energy_prices.py).

    Created on September 28th, 2026 by Enzo Henry
"""

import argparse
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from matplotlib.path import Path as ShapePath

from data_engine import json_parser
from map_placement import CITIES, OUTLINE, _latex_available
from trace_energy_prices import zone_colors

plt.rcParams["text.usetex"] = _latex_available()
plt.rcParams["font.family"] = "serif"
plt.rcParams["text.latex.preamble"] = r"\usepackage{mathptmx}"   # Times, the font of IEEEtran
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]    # fallback without TeX

ROOT = Path(__file__).resolve().parent

COLUMN_WIDTH = 252 / 72.27     # \columnwidth of IEEEtran in inches (TeX points are 1/72.27 in)
FONT_SIZE = 10                 # pt, size of the body text of IEEEtran

LON = (-11.3, 27.3)
LAT = (36.6, 61.6)

LAND_COLOR = "#f2f2ef"         # countries without any node of the topology
ZONE_STRENGTH = 0.7            # the zone colors are lightened (mixed with white) so that the links and the labels stay readable on top of them
# outlines holding no node but belonging to a country of the topology (islands and detached parts of a country, which are separate
# outlines, and Luxembourg, part of the DE_LU zone) : (lon, lat) of a point inside the outline, zone of its country.
# Sicily and Sardinia take the color of the south of the peninsula (IT_CNOR, see IT_SPLIT_LAT), and mainland Denmark the one of
# Copenhagen, although they strictly are other bidding zones (IT_SICI, IT_SARD, DK_1) that the topology does not use
EXTRA_ZONES = {
    "Luxembourg": ((6.13, 49.61), "DE_LU"),
    "Northern Ireland": ((-6.7, 54.6), "IE_SEM"),
    "Jutland": ((9.3, 56.2), "DK_2"),
    "Corsica": ((9.1, 42.1), "FR"),
    "Sardinia": ((9.0, 40.1), "IT_CNOR"),
    "Sicily": ((14.2, 37.5), "IT_CNOR"),
}
# Italy is split between two zones of the topology (Milan in IT_NORD, Rome in IT_CNOR) : the part of its outline south of IT_SPLIT_LAT
# (roughly the southern border of Emilia-Romagna, i.e. the limit between the Nord and Centre-Nord zones) and east of IT_SPLIT_LON
# is drawn in IT_CNOR over the whole country drawn in IT_NORD. The longitude keeps the western tip of Liguria, which goes below
# that latitude too, in IT_NORD where it belongs
IT_SPLIT_LAT = 44.0
IT_SPLIT_LON = 9.0

# position of each label relative to its node, in points : (dx, dy, ha, va), chosen by hand so that no label hides another one or a link
LABELS = {
    "Oslo": (-3, 4, "right", "bottom"),         "Stockholm": (0, 5, "center", "bottom"),
    "Copenhagen": (4, 0, "left", "center"),     "Glasgow": (-3, 3, "right", "bottom"),
    "Dublin": (-4, 0, "right", "center"),         "Hamburg": (0, 4, "center", "bottom"),
    "Amsterdam": (-4, 3, "right", "bottom"),    "Berlin": (4, 2, "left", "bottom"),
    "Warsaw": (4, 0, "left", "center"),         "London": (-4, -2, "right", "top"),
    "Brussels": (4, 2, "left", "bottom"),     "Frankfurt": (4, -2, "left", "top"),
    "Prague": (4, 2, "left", "bottom"),         "Paris": (-4, 0, "right", "center"),
    "Strasbourg": (-4, -3, "right", "top"),     "Munich": (4, -2, "left", "top"),
    "Vienna": (3, 3, "left", "bottom"),         "Zurich": (4, -3, "left", "top"),
    "Budapest": (4, 0, "left", "center"),       "Lyon": (-4, 0, "right", "center"),
    "Milan": (-4, -3, "right", "top"),          "Zagreb": (-4, -2, "right", "top"),
    "Belgrade": (4, 0, "left", "center"),       "Bordeaux": (-4, 0, "right", "center"),
    "Barcelona": (0, -5, "center", "top"),        "Rome": (-4, -2, "right", "top"),
    "Madrid": (0, -5, "center", "top"),         "Athens": (-4, -1, "right", "top"),
}


def clip_ring(ring, axis, value, keep_greater):
    """
        Sutherland-Hodgman clipping of one outline ring by the line coordinate[axis] = value (axis 0 : longitude, 1 : latitude),
        no shapely needed for a cut or two. Only safe when the part kept is in one piece, as for Italy. \n
        Returns: the part of the ring on the greater side of the line if keep_greater, on the smaller side otherwise
    """
    inside = (lambda point: point[axis] >= value) if keep_greater else (lambda point: point[axis] < value)
    clipped = []
    for current, following in zip(ring, ring[1:] + ring[:1]):
        if inside(current):
            clipped.append(current)
        if inside(current) != inside(following):   # the edge crosses the line : keep the crossing point
            t = (value - current[axis]) / (following[axis] - current[axis])
            clipped.append([current[i] + t * (following[i] - current[i]) for i in (0, 1)])
    return clipped


def lighten(color):
    """ zone color mixed with white, opaque (an alpha would blend the two Italian zones where they are drawn on top of each other) """
    return tuple(1 - ZONE_STRENGTH * (1 - channel) for channel in color[:3])


def zone_patches(ring, node_country):
    """
        list of (ring, zone) to draw, in that order, for one country outline : the zone of the nodes (or extra points) inside it,
        Italy getting its Centre-Nord part on top of it, and zone None for the countries of the map that are not part of the topology
    """
    shape = ShapePath(ring)
    points = [(CITIES[node], zone) for node, zone in node_country.items()] + list(EXTRA_ZONES.values())
    zones = {zone for point, zone in points if shape.contains_point(point)}
    if zones == {"IT_NORD", "IT_CNOR"}:
        # longitude first : cutting at the latitude first would leave the Ligurian tip and the peninsula in two pieces, joined by a sliver at sea
        centre_north = clip_ring(clip_ring(ring, 0, IT_SPLIT_LON, keep_greater=True), 1, IT_SPLIT_LAT, keep_greater=False)
        return [(ring, "IT_NORD"), (centre_north, "IT_CNOR")]
    assert len(zones) <= 1, f"an outline holds several bidding zones {zones}, it has to be cut like Italy"
    return [(ring, zones.pop() if zones else None)]


def main(out_dir):
    model = json_parser("nobel-eu")
    physical_graph = model["physGraph"]
    colors = zone_colors()   # the same dict as the price plot, so a country and the price curve of its zone always match
    links = {frozenset((i, j)) for i, neighbors in physical_graph.items() for j in neighbors}

    aspect = 1 / np.cos(np.radians(np.mean(LAT)))
    height = COLUMN_WIDTH * (LAT[1] - LAT[0]) * aspect / (LON[1] - LON[0])
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, height))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    for outline in json.loads(OUTLINE.read_text()):
        for ring, zone in zone_patches(outline, model["node_country"]):
            facecolor = LAND_COLOR if zone is None else lighten(colors[zone])
            ax.add_patch(Polygon(ring, closed=True, facecolor=facecolor, edgecolor="#c8c8c8", linewidth=0.4, zorder=0))

    for link in links:
        i, j = tuple(link)
        (xi, yi), (xj, yj) = CITIES[i], CITIES[j]
        ax.plot([xi, xj], [yi, yj], color="#1b1f5e", linewidth=0.9, zorder=1)

    xs, ys = zip(*(CITIES[node] for node in physical_graph))
    ax.scatter(xs, ys, s=12, facecolor="white", edgecolor="#1b1f5e", linewidths=0.9, zorder=2)

    for node in physical_graph:
        dx, dy, ha, va = LABELS[node]
        ax.annotate(node, CITIES[node], textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                    fontsize=FONT_SIZE, zorder=3,
                    bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75))

    ax.set_xlim(*LON)
    ax.set_ylim(*LAT)
    ax.set_aspect(aspect)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#c8c8c8")
        side.set_linewidth(0.5)

    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg"):
        fig.savefig(out_dir / f"nobel-eu.{extension}")      # no bbox_inches="tight" : it would change the printed size
        print(f"{out_dir / f'nobel-eu.{extension}'} written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(ROOT / "figures_readme"))
    args = parser.parse_args()
    main(Path(args.out_dir))
