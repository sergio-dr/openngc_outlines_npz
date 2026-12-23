"""
Builds the DSO outline file used by astrocalc.chart from either:

- OpenNGC's `surfaces_catgen.dat` (text, CC-BY-SA-4.0),
  https://github.com/mattiaverga/OpenNGC/tree/master/outlines
- Cartes du Ciel / Skychart's binary `skychart_ons.dat`
  (cat/DSoutlines/ons.dat; provenance of the extra outlines is unclear).

The result is an .npz with arrays: ra, dec (degrees, J2000), offsets (vertex
range of each polygon), level (1: faint outer ... 3: bright core) and id (the
matching identifier in the DSO catalogue, '' if none).

Usage:
    python build_dso_outlines.py openngc surfaces_catgen.dat dso_outlines_openngc.npz
"""

import argparse
import re

import numpy as np
import pandas as pd

from astrocalc import skyproj
from astrocalc.chart import SkyChart

# Grey levels stored by Skychart in the first vertex of every polygon
SKYCHART_LEVELS = {0x333333: 1, 0x555555: 2, 0x888888: 3}


def read_openngc(fname):
    """List of (name, level, vertices) from a catgen text file."""
    polygons, vertices, name, level = [], [], "", 1
    with open(fname, encoding="utf-8") as f:
        for line in f:
            fields = line.split()
            if not fields or line.startswith("#"):
                continue
            vertices.append((float(fields[0]), float(fields[1])))
            if fields[2] == "0":  # first vertex: level and name
                level, name = int(fields[3]), re.sub(r"_lv\d+$", "", fields[4])
            elif fields[2] == "1":  # last vertex
                polygons.append((name, level, np.array(vertices)))
                vertices = []
    return polygons


def read_skychart(fname):
    """List of (name, level, vertices) from Skychart's binary file."""
    # 13 byte records: RA (mas), Dec + 90º (mas), vertex type, colour
    dtype = np.dtype([("ra", "<i4"), ("dec", "<i4"), ("type", "u1"), ("color", "<u4")])
    data = np.fromfile(fname, dtype=dtype)
    ra = data["ra"] / 3600e3
    dec = data["dec"] / 3600e3 - 90.0
    ends = np.flatnonzero(data["type"] == 1) + 1
    starts = np.r_[0, ends[:-1]]
    return [
        ("", SKYCHART_LEVELS.get(int(data["color"][i]), 2), np.c_[ra[i:j], dec[i:j]])
        for i, j in zip(starts, ends)
    ]


def match_catalogue(polygons, dsos):
    """Catalogue identifier of each polygon: by name, or else by position."""
    cat_ids = (dsos.cat1 + dsos.id1).to_numpy(dtype=str)
    known = set(cat_ids)
    positions = skyproj.radec_to_vec(
        dsos.ra.to_numpy(float) * 15.0, dsos.dec.to_numpy(float)
    )
    radii = np.fmax(dsos.r1.to_numpy(float), 1.0) / 120.0  # degrees

    ids = []
    for name, _, vertices in polygons:
        # M045 -> M45, IC0447 -> IC447
        short = re.sub(r"^([A-Za-z]+)0+(?=\d)", r"\1", name)
        if short in known:
            ids.append(short)
            continue

        v = skyproj.radec_to_vec(vertices[:, 0], vertices[:, 1])
        center = skyproj.normalize(v.mean(axis=0))
        radius = np.degrees(np.arccos(np.clip(v @ center, -1, 1))).max()
        separation = np.degrees(np.arccos(np.clip(positions @ center, -1, 1)))
        ratio = radii / max(radius, 1e-3)
        candidates = np.flatnonzero(
            (separation < radius) & (ratio > 0.25) & (ratio < 4.0)
        )

        ra_c, dec_c = skyproj.vec_to_radec(center)
        local = skyproj.Projection("stereo", ra_c, dec_c)
        ring = local.forward(v)
        best, best_score = "", np.inf
        for k in candidates:
            inside = skyproj.point_in_ring(*local.forward(positions[k]), ring)
            if not inside and separation[k] > 0.5 * radius:
                continue
            score = abs(np.log(ratio[k])) + separation[k] / radius
            if score < best_score:
                best, best_score = cat_ids[k], score
        ids.append(best)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", choices=["openngc", "skychart"])
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    reader = {"openngc": read_openngc, "skychart": read_skychart}[args.source]
    polygons = reader(args.input)

    catalogue = SkyChart(dso_outlines=None)
    dsos = pd.read_parquet(catalogue.get_cache_path(catalogue.reg_dsos_db_fname))
    ids = match_catalogue(polygons, dsos)

    vertices = np.vstack([p[2] for p in polygons]).astype(np.float32)
    np.savez_compressed(
        args.output,
        ra=vertices[:, 0],
        dec=vertices[:, 1],
        offsets=np.cumsum([0] + [len(p[2]) for p in polygons]).astype(np.int32),
        level=np.array([p[1] for p in polygons], dtype=np.uint8),
        id=np.array(ids),
    )
    matched = sum(bool(i) for i in ids)
    print(
        f"{len(polygons)} polygons, {len(vertices)} vertices, "
        f"{matched} matched -> {args.output}"
    )


if __name__ == "__main__":
    main()
