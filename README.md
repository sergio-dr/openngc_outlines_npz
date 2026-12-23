# OpenNGC outlines in npz format

Outlines of deep sky objects in a compact NumPy file, ready to be drawn on star
charts. Used by `astrocalc.chart`.

## dso_outlines_openngc.npz

Outlines converted with `build_dso_outlines.py` from `surfaces_catgen.dat` of
the [OpenNGC](https://github.com/mattiaverga/OpenNGC) project by Mattia Verga,
licensed under [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The converted file is distributed under the same licence.

## Data format

A compressed `.npz` with five arrays, for 513 polygons and 28879 vertices:

| Array     | Type    | Length | Content |
|-----------|---------|--------|---------|
| `ra`      | float32 | 28879  | Right ascension of the vertices, degrees (J2000), in [0, 360) |
| `dec`     | float32 | 28879  | Declination of the vertices, degrees (J2000) |
| `offsets` | int32   | 514    | Polygon `k` has the vertices `offsets[k]:offsets[k + 1]` |
| `level`   | uint8   | 513    | Brightness level: 1 (faint, outer), 2 or 3 (bright core) |
| `id`      | str     | 513    | Catalogue name of the object, e.g. `M42`; `''` if not identified |

- Polygons are closed: the last vertex repeats the first one.
- An object may have several polygons, of the same or different levels.
- Some polygons cross RA = 0, so join the vertices along great circles (or
  unwrap the right ascension) when drawing them.
- The names are those of the catalogue in
  [at-hyg-parquet](https://github.com/sergio-dr/at-hyg-parquet) (`cat1` + `id1`),
  matched by name or else by position; 160 polygons have one.

## How to open it

```python
import numpy as np

with np.load("dso_outlines_openngc.npz") as data:
    ra, dec, offsets = data["ra"], data["dec"], data["offsets"]
    level, ids = data["level"], data["id"]

for k in np.flatnonzero(ids == "M42"):
    i, j = offsets[k], offsets[k + 1]
    print(level[k], ra[i:j], dec[i:j])
```

## Rebuilding the file

The script needs [astrocalc](https://github.com/sergio-dr/astrocalc):

```bash
python build_dso_outlines.py openngc surfaces_catgen.dat dso_outlines_openngc.npz
```
