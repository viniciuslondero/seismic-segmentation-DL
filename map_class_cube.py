# =============================================================================
#  map_class_cube.py
#
#  Turns a 3D class cube written by predict_saved_model.py (predictions_3d
#  folder) into maps and 3D bodies. Four roles are given to the classes
#  (names below, in the configuration):
#
#     unit       the classes that make up the unit of interest
#     thickness  the ones whose voxels count as its thickness
#     body       a thin class inside it, grouped into 3D bodies
#     clean      the class whose uninterrupted intervals are looked for
#
#  For each trace:
#     top, base         first and last voxel of the unit classes
#     thickness         voxels of the thickness classes x sample interval
#     body_thickness    voxels of the body class x sample interval
#     n_layers          number of separate layers of the body class crossed
#     clean_thickness   thickest interval of the clean class not interrupted
#                       by any other class (or by no-data)
#     clean_top, clean_base   where that interval is
#
#  3D bodies: voxels of the body class that share a face are one body.
#
#  Outputs (in <OUT_DIR>):
#     maps_<cube>.npz      the maps above, (inlines, crosslines), with the line
#                          numbers and X/Y of every trace
#     maps_<cube>.txt      the same as an ASCII table, one row per trace of the
#                          unit (WRITE_TABLE)
#     maps_<cube>.png      figure with the main maps
#     bodies_<cube>.csv    one row per 3D body: size, extent and position
#     stats_<cube>.json    summary numbers
#
#  Nothing is smoothed or removed: the cube is measured as it is. The lines of
#  the cube are taken as neighbours, so build it with every line of the survey
#  -- on a decimated cube, bodies are linked across the skipped lines. Volumes
#  are in m3 only if the vertical axis is depth in metres.
#
#  Needs: numpy, scipy, segyio, matplotlib. No GPU. Set the variables below and
#  run the whole file (F5 in Spyder, or `python map_class_cube.py`).
# =============================================================================

#%% Configuration
import csv
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import segyio
from scipy import sparse
from scipy.sparse.csgraph import connected_components

# Project folder: the folder this script is in (current folder if run without a file).
ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# ---- THE CLASS CUBE ----------------------------------------------------------
SEGY_PATH = os.path.join(ROOT, "segmentation_output", "predictions_3d",
                         "class_cube_unetplusplus_8dir-mean_1000-1100_step2_despeckled.sgy")
OUT_DIR = os.path.join(ROOT, "segmentation_output", "maps")

# Class names in the order of CLASS_SCHEME in train_segmentation.py (the
# prediction script prints the codes of the checkpoint it used -- they must
# match).
CLASS_NAMES = ["Class 1", "Class 2", "Class 3",
               "Class 4", "Class 5", "Class 6"]

# ---- WHAT EACH CLASS IS USED FOR (see the header) ----------------------------
UNIT_CLASSES = ["Class 1", "Class 2", "Class 3"]
THICKNESS_CLASSES = ["Class 1", "Class 3"]
BODY_CLASS = "Class 3"
CLEAN_CLASS = "Class 1"

# Areas reported in the summary: where clean_thickness is at least each of
# these values (in the cube's vertical units).
CLEAN_MIN_THICKNESS = [300.0, 500.0]

# ---- OUTPUT ------------------------------------------------------------------
WRITE_TABLE = True           # the ASCII table can be large: ~70 bytes per trace
TABLE_EMPTY = -999.25        # value written where a map has no value
SHOW_FIGURE = True

ILINE_BYTE = 189
XLINE_BYTE = 193


#%% Helpers
def class_codes(names):
    """Class codes (positions in CLASS_NAMES) of one name or a list of names."""
    names = [names] if isinstance(names, str) else list(names)
    unknown = [n for n in names if n not in CLASS_NAMES]
    if unknown:
        raise ValueError(f"{unknown} not in CLASS_NAMES {CLASS_NAMES}.")
    return [CLASS_NAMES.index(n) for n in names]


def trace_xy(f):
    """(n_traces, 2) real-world X/Y with the SEG-Y coordinate scalar applied."""
    x = f.attributes(segyio.TraceField.CDP_X)[:].astype(np.float64)
    y = f.attributes(segyio.TraceField.CDP_Y)[:].astype(np.float64)
    if np.all(x == 0) and np.all(y == 0):
        x = f.attributes(segyio.TraceField.SourceX)[:].astype(np.float64)
        y = f.attributes(segyio.TraceField.SourceY)[:].astype(np.float64)
    scal = f.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(np.float64)
    mult = np.ones_like(scal)
    mult[scal < 0] = 1.0 / np.abs(scal[scal < 0])
    mult[scal > 0] = scal[scal > 0]
    return np.column_stack([x * mult, y * mult])


def longest_runs(m):
    """
    Longest run of True along the last axis of m (n_traces, n_samples).
    Returns its length and first sample per trace (0 and -1 where there is
    none; the shallowest one if two are equally long).
    """
    n, ns = m.shape
    length, first = np.zeros(n, np.int32), np.full(n, -1, np.int32)
    padded = np.zeros((n, ns + 2), np.int8)
    padded[:, 1:-1] = m
    step = np.diff(padded, axis=1)
    tr, start = np.nonzero(step == 1)          # both in trace, then sample order,
    _, stop = np.nonzero(step == -1)           # so starts and stops pair up
    if tr.size:
        run = stop - start
        order = np.lexsort((start, -run, tr))
        t, k = np.unique(tr[order], return_index=True)
        length[t], first[t] = run[order][k], start[order][k]
    return length, first


def label_bodies(flat, shape):
    """
    Group voxels that share a face. flat: sorted flat indices of the voxels in
    a cube of `shape` (inlines, crosslines, samples). Returns the body number
    of each voxel (0, 1, ...) and the number of bodies. Works on the listed
    voxels only, so the cube itself is never held in memory.
    """
    n = len(flat)
    if n == 0:
        return np.zeros(0, np.int32), 0
    _, nx, ns = shape
    a, b = [], []
    for stride, inside in ((1, flat % ns < ns - 1),                    # next sample
                           (ns, flat // ns % nx < nx - 1),             # next crossline
                           (ns * nx, np.ones(n, bool))):               # next inline
        src = np.flatnonzero(inside)
        want = flat[src] + stride
        pos = np.minimum(np.searchsorted(flat, want), n - 1)
        hit = flat[pos] == want
        a.append(src[hit])
        b.append(pos[hit])
    a, b = np.concatenate(a), np.concatenate(b)
    graph = sparse.coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    n_bodies, body = connected_components(graph, directed=False)
    return body, n_bodies


#%% Read the cube, one inline at a time
if not os.path.isfile(SEGY_PATH):
    raise FileNotFoundError(f"SEGY_PATH does not exist: {SEGY_PATH}")
stem = os.path.splitext(os.path.basename(SEGY_PATH))[0]
os.makedirs(OUT_DIR, exist_ok=True)

unit_codes, thick_codes = class_codes(UNIT_CLASSES), class_codes(THICKNESS_CLASSES)
body_code, clean_code = class_codes(BODY_CLASS)[0], class_codes(CLEAN_CLASS)[0]

t0 = time.time()
with segyio.open(SEGY_PATH, mode="r", iline=ILINE_BYTE, xline=XLINE_BYTE) as f:
    ilines, xlines = np.asarray(f.ilines), np.asarray(f.xlines)
    z = np.asarray(f.samples, dtype=np.float64)
    NI, NX, NS = len(ilines), len(xlines), len(z)
    if f.tracecount != NI * NX:
        raise ValueError(f"The cube is not a full rectangle of {NI} x {NX} traces.")
    dz = float(z[1] - z[0])
    xy = trace_xy(f)
    xy = (xy.reshape(NI, NX, 2) if f.sorting == segyio.TraceSortingFormat.INLINE_SORTING
          else xy.reshape(NX, NI, 2).transpose(1, 0, 2))
    # Bin vectors along each direction, from the survey corners
    v_il = (xy[-1, 0] - xy[0, 0]) / max(NI - 1, 1)
    v_xl = (xy[0, -1] - xy[0, 0]) / max(NX - 1, 1)
    bin_il, bin_xl = float(np.linalg.norm(v_il)), float(np.linalg.norm(v_xl))
    bin_area = float(abs(v_il[0] * v_xl[1] - v_il[1] * v_xl[0]))
    print(f"{os.path.basename(SEGY_PATH)}: {NI} inlines x {NX} crosslines x {NS} samples, "
          f"bins {bin_il:.1f} x {bin_xl:.1f}, z {z[0]:g}-{z[-1]:g} step {dz:g}")
    if bin_area == 0:
        print("WARNING: no usable X/Y in the trace headers -- areas and volumes will be 0.")

    live = np.zeros((NI, NX), bool)
    top_i, base_i = np.full((NI, NX), -1, np.int32), np.full((NI, NX), -1, np.int32)
    n_thick, n_body, n_layers, n_clean = (np.zeros((NI, NX), np.int32) for _ in range(4))
    clean_i = np.full((NI, NX), -1, np.int32)
    voxels = []
    for k, number in enumerate(ilines):
        c = np.rint(f.iline[int(number)]).astype(np.int16)          # (NX, NS)
        live[k] = (c >= 0).any(1)
        unit = np.isin(c, unit_codes)
        has = unit.any(1)
        top_i[k] = np.where(has, unit.argmax(1), -1)
        base_i[k] = np.where(has, NS - 1 - unit[:, ::-1].argmax(1), -1)
        n_thick[k] = np.isin(c, thick_codes).sum(1)
        b = c == body_code
        n_body[k] = b.sum(1)
        n_layers[k] = (b[:, 1:] & ~b[:, :-1]).sum(1) + b[:, 0]
        n_clean[k], clean_i[k] = longest_runs(c == clean_code)
        voxels.append(np.flatnonzero(b).astype(np.int64) + k * NX * NS)
        if (k + 1) % 200 == 0 or k + 1 == NI:
            print(f"  {k + 1}/{NI} inlines, {time.time() - t0:.0f} s", flush=True)
voxels = np.concatenate(voxels)


def _at(idx):
    return np.where(idx >= 0, z[np.maximum(idx, 0)], np.nan)


maps = {
    "top": _at(top_i),
    "base": _at(base_i),
    "thickness": n_thick * dz,
    "body_thickness": n_body * dz,
    "n_layers": n_layers,
    "clean_thickness": n_clean * dz,
    "clean_top": _at(clean_i),
    "clean_base": _at(clean_i) + n_clean * dz,       # = top + thickness
}
np.savez_compressed(os.path.join(OUT_DIR, f"maps_{stem}.npz"), live=live, ilines=ilines,
                    xlines=xlines, x=xy[..., 0], y=xy[..., 1],
                    **{k: v.astype(np.float32) for k, v in maps.items()})

#%% 3D bodies
body, n_bodies = label_bodies(voxels, (NI, NX, NS))
trace, iz = voxels // NS, voxels % NS
ii, ij = trace // NX, trace % NX
size = np.bincount(body, minlength=n_bodies)
# footprint: distinct traces of each body (voxels are sorted, so the voxels of
# one body on one trace may be apart but the pairs can be made unique)
pairs = np.unique(body.astype(np.int64) * (NI * NX) + trace)
footprint = np.bincount(pairs // (NI * NX), minlength=n_bodies)
lo = {k: np.full(n_bodies, np.iinfo(np.int64).max) for k in ("i", "j", "z")}
hi = {k: np.full(n_bodies, -1, np.int64) for k in ("i", "j", "z")}
mid = {}
for k, v in (("i", ii), ("j", ij), ("z", iz)):
    np.minimum.at(lo[k], body, v)
    np.maximum.at(hi[k], body, v)
    mid[k] = np.bincount(body, weights=v, minlength=n_bodies) / np.maximum(size, 1)
order = np.argsort(-size, kind="stable")              # largest body first

with open(os.path.join(OUT_DIR, f"bodies_{stem}.csv"), "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(["body_id", "voxels", "volume", "footprint_km2", "extent_across_inlines",
                "extent_across_crosslines", "height", "z_top", "z_base",
                "centre_inline", "centre_crossline", "centre_x", "centre_y", "centre_z"])
    for rank, b in enumerate(order, 1):
        ci, cj = int(round(mid["i"][b])), int(round(mid["j"][b]))
        w.writerow([rank, size[b], round(size[b] * bin_area * dz, 1),
                    round(footprint[b] * bin_area / 1e6, 6),
                    round((hi["i"][b] - lo["i"][b] + 1) * bin_il, 1),
                    round((hi["j"][b] - lo["j"][b] + 1) * bin_xl, 1),
                    round((hi["z"][b] - lo["z"][b] + 1) * dz, 2),
                    round(z[lo["z"][b]], 2), round(z[hi["z"][b]], 2),
                    int(ilines[ci]), int(xlines[cj]),
                    round(xy[ci, cj, 0], 1), round(xy[ci, cj, 1], 1),
                    round(z[0] + mid["z"][b] * dz, 1)])
print(f"{n_bodies} bodies of {BODY_CLASS}, {time.time() - t0:.0f} s")

#%% Summary
present = maps["thickness"] > 0
crossed = present & (n_layers > 0)
km2 = bin_area / 1e6


def _median(a):
    return float(np.median(a)) if a.size else None


stats = {
    "cube": os.path.basename(SEGY_PATH),
    "unit_classes": UNIT_CLASSES, "thickness_classes": THICKNESS_CLASSES,
    "body_class": BODY_CLASS, "clean_class": CLEAN_CLASS,
    "area_live_km2": float(live.sum() * km2),
    "area_unit_km2": float(present.sum() * km2),
    "thickness_median": _median(maps["thickness"][present]),
    "thickness_max": float(maps["thickness"].max()),
    "volume_km3": float(maps["thickness"].sum() * km2 / 1e3),
    "body_fraction_of_thickness": float(n_body.sum() / max(n_thick.sum(), 1)),
    "traces_crossing_a_body": float(crossed.sum() / max(present.sum(), 1)),
    "thickness_median_where_crossed": _median(maps["thickness"][crossed]),
    "thickness_median_where_not_crossed": _median(maps["thickness"][present & ~crossed]),
    "bodies": int(n_bodies),
    "body_voxels_median": _median(size),
    "largest_body_footprint_km2": float(footprint[order[0]] * km2) if n_bodies else None,
    "area_clean_km2": {f">= {t:g}": float((maps["clean_thickness"] >= t).sum() * km2)
                       for t in CLEAN_MIN_THICKNESS},
    "area_clean_fraction_of_unit": {f">= {t:g}": float((maps["clean_thickness"] >= t).sum()
                                                       / max(present.sum(), 1))
                                    for t in CLEAN_MIN_THICKNESS},
}
with open(os.path.join(OUT_DIR, f"stats_{stem}.json"), "w") as out:
    json.dump(stats, out, indent=1)
print(json.dumps(stats, indent=1))

#%% ASCII table
if WRITE_TABLE:
    sel = present | (top_i >= 0)
    cols = [xy[..., 0][sel], xy[..., 1][sel]] + [
        np.nan_to_num(np.asarray(v, dtype=np.float64)[sel], nan=TABLE_EMPTY) for v in maps.values()]
    np.savetxt(os.path.join(OUT_DIR, f"maps_{stem}.txt"), np.column_stack(cols), fmt="%.8g",
               header=" ".join(["x", "y", *maps]), comments="")

#%% Figure
panels = [("top", "Top of the unit", "viridis_r"), ("thickness", "Thickness", "viridis"),
          ("n_layers", f"Layers of {BODY_CLASS} crossed", "magma"),
          ("clean_thickness", f"Thickest uninterrupted {CLEAN_CLASS}", "viridis")]
fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
for ax, (key, title, cmap) in zip(axes.flat, panels):
    a = np.where(present, maps[key], np.nan)
    im = ax.imshow(a, origin="lower", cmap=cmap, interpolation="nearest",
                   vmax=np.nanpercentile(a, 99.5) if present.any() else None,
                   extent=[-bin_xl / 2e3, (NX - 0.5) * bin_xl / 1e3,
                           -bin_il / 2e3, (NI - 0.5) * bin_il / 1e3] if bin_area else None)
    ax.set_title(title)
    ax.set_xlabel("Distance along inlines (km)" if bin_area else "Crossline index")
    ax.set_ylabel("Distance along crosslines (km)" if bin_area else "Inline index")
    fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(os.path.join(OUT_DIR, f"maps_{stem}.png"), dpi=200)
if SHOW_FIGURE:
    plt.show()
plt.close(fig)
print(f"Done in {time.time() - t0:.0f} s. Results in {OUT_DIR}")
