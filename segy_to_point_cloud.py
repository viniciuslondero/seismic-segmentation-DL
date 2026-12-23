# =============================================================================
#  segy_to_point_cloud.py
#
#  Converts a 3D cube written by predict_saved_model.py (predictions_3d
#  folder) into an ASCII point cloud with four columns:
#
#        x  y  z  value
#
#  x, y   real-world coordinates from each trace's CDP_X / CDP_Y header
#         (coordinate scalar applied)
#  z      the cube's vertical axis (its sample values: depth or time,
#         whatever the source volume uses), optionally made negative
#         downward -- see Z_NEGATIVE_DOWN
#  value  the cube's sample value:
#           class_cube_*.sgy          -> class code (integer)
#           <class>_prob_cube_*.sgy   -> that class's probability (0-1),
#                                        e.g. the chance of Class 3
#
#  Samples equal to -1 (outside the ROI / never evaluated) are always
#  dropped. A full cube is ~3.4 billion samples (~100 GB of text), so
#  use the filters below (classes to keep, minimum probability, decimation,
#  z window) to keep the cloud to a size a viewer can open. The script
#  estimates the output size first and stops if it is over MAX_OUTPUT_GB.
#
#  Output loads in Petrel (Import -> "General points (ASCII)" or
#  "Points with attributes"), CloudCompare, Paraview, etc.
#
#  Needs: numpy, segyio. Run the whole file (F5 in Spyder, or
#  `python segy_to_point_cloud.py`) after setting the variables below.
# =============================================================================

#%% Configuration
import os
import time

import numpy as np
import segyio

# Project folder: the folder this script is in (current folder if run without a file).
ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# ---- THE CUBE TO CONVERT ----------------------------------------------------
SEGY_PATH = os.path.join(ROOT, "segmentation_output", "predictions_3d",
                         "class_cube_unetplusplus_both-max_1000-1100_step2.sgy")
# e.g. the chance of Class 3 instead:
# SEGY_PATH = os.path.join(ROOT, "segmentation_output", "predictions_3d",
#                          "class_3_prob_cube_unet_inline_1000-1100_step2.sgy")

# Output file. None = <ROOT>/segmentation_output/point_clouds/<cube name>.txt
OUT_PATH = None

# ---- WHAT THE VALUE COLUMN IS -----------------------------------------------
# "auto": "class" if the file name contains "class_cube", "prob" if it
# contains "prob"; otherwise decided from the values (all integers = class).
VALUE_KIND = "auto"          # "auto", "class" or "prob"

# Class codes, in the order of CLASS_SCHEME in train_segmentation.py (the
# prediction script prints the codes of the checkpoint it used -- they must
# match). Only used for names in the summary and for KEEP_CLASSES by name.
CLASS_NAMES = ["Class 1", "Class 2", "Class 3",
               "Class 4", "Class 5", "Class 6"]

# Class cube only: classes to export, by code or name, e.g. ["Class 3"] or
# [1, 2]. None = every class.
KEEP_CLASSES = ["Class 1", "Class 2", "Class 3", "Class 4"]

# Probability cube only: keep points with probability >= MIN_PROB.
# None = keep every evaluated point (very large -- probabilities are
# mostly near 0 away from the class).
MIN_PROB = 0.5

# ---- SIZE CONTROL -----------------------------------------------------------
# Keep every Nth inline, every Nth crossline and every Nth sample (counted
# over the lines/samples PRESENT in the cube, so on a step-2 cube
# INLINE_STEP=2 keeps every 4th inline number). 1 = keep everything.
INLINE_STEP = 1
XLINE_STEP = 1
# Cubes from predict_saved_model.py: ~25 m between traces both ways, 5 m
# between samples -- 5x denser vertically, so SAMPLE_STEP thins it first.
SAMPLE_STEP = 2
# Vertical window in the cube's z units, e.g. (3000, 6000). None = all.
Z_RANGE = None
# Inline / crossline number windows, e.g. (2000, 3000). None = all.
INLINE_RANGE = None
XLINE_RANGE = None

# ---- CROP (real-world X/Y) --------------------------------------------------
# Keep only traces whose X/Y fall inside this rectangle (edges included).
# The rectangle is aligned with the X/Y axes, not with the inlines /
# crosslines, so on a rotated survey it cuts across lines. Applied on top
# of INLINE_RANGE / XLINE_RANGE. CROP = False exports the whole area.
CROP = True
CROP_X = (382469.20, 390505.72)      # (min X, max X)
CROP_Y = (7409258.77, 7417280.41)    # (min Y, max Y)

# Stop before writing if the estimated file is larger than this (GB).
# None = no limit.
MAX_OUTPUT_GB = 10.0

# ---- OUTPUT FORMAT ----------------------------------------------------------
# True writes z as negative numbers (Petrel / most 3D viewers treat z as
# elevation, so depth or time below datum is negative). False keeps the
# cube's own positive-down values.
Z_NEGATIVE_DOWN = True
DELIMITER = " "              # " " for .txt/.xyz, "," for .csv
WRITE_HEADER = True          # first line "x y z class" / "x y z <name>_prob"
# The cubes store X/Y as whole metres and z on a 5 m grid, so decimals
# would only add ".00" to every row. Raise them for a cube with finer values.
XY_DECIMALS = 0
Z_DECIMALS = 0
PROB_DECIMALS = 4

ILINE_BYTE = 189
XLINE_BYTE = 193
TRACES_PER_CHUNK = 4000      # traces read per block; lower if RAM is tight


#%% Helpers
def trace_xy(f):
    """(n_traces, 2) real-world X/Y with the SEG-Y coordinate scalar applied."""
    raw_x = f.attributes(segyio.TraceField.CDP_X)[:].astype(np.float64)
    raw_y = f.attributes(segyio.TraceField.CDP_Y)[:].astype(np.float64)
    if np.all(raw_x == 0) and np.all(raw_y == 0):
        raw_x = f.attributes(segyio.TraceField.SourceX)[:].astype(np.float64)
        raw_y = f.attributes(segyio.TraceField.SourceY)[:].astype(np.float64)
        print("CDP_X/Y empty -> using SourceX/SourceY")
    scal = f.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(np.float64)
    mult = np.ones_like(scal)
    mult[scal < 0] = 1.0 / np.abs(scal[scal < 0])
    mult[scal > 0] = scal[scal > 0]
    return np.column_stack([raw_x * mult, raw_y * mult])


def every_nth_present(numbers, step, window):
    """Mask over traces: line number inside `window` and its rank among the
    cube's distinct line numbers a multiple of `step`."""
    uniq = np.unique(numbers)
    if window is not None:
        uniq = uniq[(uniq >= window[0]) & (uniq <= window[1])]
    kept = uniq[::max(int(step), 1)]
    return np.isin(numbers, kept)


def resolve_classes(keep):
    if keep is None:
        return None
    codes = []
    for k in keep:
        if isinstance(k, str):
            if k not in CLASS_NAMES:
                raise ValueError(f"KEEP_CLASSES: '{k}' is not in CLASS_NAMES {CLASS_NAMES}.")
            codes.append(CLASS_NAMES.index(k))
        else:
            codes.append(int(k))
    return np.array(sorted(set(codes)), dtype=np.float32)


def class_label(code):
    code = int(code)
    return CLASS_NAMES[code] if 0 <= code < len(CLASS_NAMES) else f"class {code}"


def point_mask(block, kind, keep_codes):
    """Boolean mask of samples to keep in a (n_traces, n_samples) block."""
    m = block >= 0                              # -1 = not evaluated
    if kind == "class":
        if keep_codes is not None:
            m &= np.isin(block, keep_codes)
    elif MIN_PROB is not None:
        m &= block >= MIN_PROB
    return m


#%% Open the cube and select traces / samples
if not os.path.isfile(SEGY_PATH):
    raise FileNotFoundError(f"SEGY_PATH does not exist: {SEGY_PATH}")

stem = os.path.splitext(os.path.basename(SEGY_PATH))[0]
if OUT_PATH is None:
    OUT_PATH = os.path.join(ROOT, "segmentation_output", "point_clouds", f"{stem}.txt")
os.makedirs(os.path.dirname(os.path.abspath(OUT_PATH)), exist_ok=True)

t0 = time.time()
print("Reading trace headers and sampling the cube for a size estimate "
      "(1-3 min on a full cube)...")
f = segyio.open(SEGY_PATH, mode="r", ignore_geometry=True)
try:
    samples = np.asarray(f.samples, dtype=np.float64)
    n_traces = f.tracecount
    il = f.attributes(ILINE_BYTE)[:]
    xl = f.attributes(XLINE_BYTE)[:]
    xy = trace_xy(f)
    print(f"{os.path.basename(SEGY_PATH)}: {n_traces:,} traces x {len(samples)} samples "
          f"| inlines {il.min()}-{il.max()} ({len(np.unique(il))}) "
          f"| crosslines {xl.min()}-{xl.max()} ({len(np.unique(xl))}) "
          f"| z {samples[0]:g}-{samples[-1]:g} step {samples[1] - samples[0]:g}")

    trace_sel = (every_nth_present(il, INLINE_STEP, INLINE_RANGE)
                 & every_nth_present(xl, XLINE_STEP, XLINE_RANGE))
    if CROP:
        x_lo, x_hi = sorted(CROP_X)
        y_lo, y_hi = sorted(CROP_Y)
        in_crop = ((xy[:, 0] >= x_lo) & (xy[:, 0] <= x_hi)
                   & (xy[:, 1] >= y_lo) & (xy[:, 1] <= y_hi))
        print(f"Crop X {x_lo:.2f}-{x_hi:.2f}, Y {y_lo:.2f}-{y_hi:.2f}: "
              f"{int(in_crop.sum()):,} of {n_traces:,} traces inside "
              f"(cube spans X {xy[:, 0].min():.2f}-{xy[:, 0].max():.2f}, "
              f"Y {xy[:, 1].min():.2f}-{xy[:, 1].max():.2f}).")
        if not in_crop.any():
            raise ValueError("No trace of the cube falls inside CROP_X / CROP_Y -- "
                             "check the coordinates (and that X and Y are not swapped).")
        trace_sel &= in_crop
    sample_idx = np.arange(len(samples))
    if Z_RANGE is not None:
        sample_idx = sample_idx[(samples >= Z_RANGE[0]) & (samples <= Z_RANGE[1])]
    sample_idx = sample_idx[::max(int(SAMPLE_STEP), 1)]
    sel_traces = np.flatnonzero(trace_sel)
    if len(sel_traces) == 0 or len(sample_idx) == 0:
        raise ValueError("The inline/crossline/z selection leaves nothing to export.")
    z_out = samples[sample_idx] * (-1.0 if Z_NEGATIVE_DOWN else 1.0)
    s_lo, s_hi = int(sample_idx[0]), int(sample_idx[-1]) + 1
    sample_idx_rel = sample_idx - s_lo
    print(f"Selected {len(sel_traces):,} traces x {len(sample_idx)} samples "
          f"= {len(sel_traces) * len(sample_idx):,} candidate points.")

    # ---- Decide what the value column is (from a random sample of traces)
    rng = np.random.default_rng(0)
    probe = np.sort(rng.choice(sel_traces, size=min(3000, len(sel_traces)), replace=False))
    probe_block = np.stack([f.trace.raw[int(i)][s_lo:s_hi][sample_idx_rel] for i in probe])
    kind = VALUE_KIND
    if kind == "auto":
        name = os.path.basename(SEGY_PATH).lower()
        if "class_cube" in name:
            kind = "class"
        elif "prob" in name:
            kind = "prob"
        else:
            valid = probe_block[probe_block >= 0]
            kind = "class" if valid.size and np.all(valid == np.round(valid)) else "prob"
    if kind not in ("class", "prob"):
        raise ValueError(f"VALUE_KIND must be 'auto', 'class' or 'prob', not {VALUE_KIND!r}.")
    keep_codes = resolve_classes(KEEP_CLASSES) if kind == "class" else None

    if kind == "class":
        value_name = "class"
        fmt = f"%.{XY_DECIMALS}f{DELIMITER}%.{XY_DECIMALS}f{DELIMITER}%.{Z_DECIMALS}f{DELIMITER}%d"
        what = ("all classes" if keep_codes is None else
                "classes " + ", ".join(f"{int(c)}={class_label(c)}" for c in keep_codes))
        print(f"Value column: class code ({what}).")
    else:
        pre = stem.split("_prob_cube")[0] if "_prob_cube" in stem else ""
        value_name = f"{pre}_prob" if pre else "prob"
        fmt = (f"%.{XY_DECIMALS}f{DELIMITER}%.{XY_DECIMALS}f{DELIMITER}%.{Z_DECIMALS}f"
               f"{DELIMITER}%.{PROB_DECIMALS}f")
        print(f"Value column: probability ({value_name}), "
              f"{'every evaluated point' if MIN_PROB is None else f'>= {MIN_PROB}'}.")

    # ---- Estimate output size before writing anything
    probe_kept = int(point_mask(probe_block, kind, keep_codes).sum())
    est_points = probe_kept / len(probe) * len(sel_traces)
    sample_rows = "\n".join(fmt % (xy[0, 0], xy[0, 1], z_out[-1], 1 if kind == "class" else 0.5)
                            for _ in range(10))
    bytes_per_row = len(sample_rows) / 10 + 1
    est_gb = est_points * bytes_per_row / 1e9
    print(f"Estimated output: ~{est_points:,.0f} points, ~{est_gb:.2f} GB.")
    if MAX_OUTPUT_GB is not None and est_gb > MAX_OUTPUT_GB:
        raise RuntimeError(
            f"Estimated output (~{est_gb:.1f} GB) is over MAX_OUTPUT_GB={MAX_OUTPUT_GB}. "
            f"Tighten KEEP_CLASSES / MIN_PROB, raise INLINE_STEP / XLINE_STEP / SAMPLE_STEP, "
            f"set Z_RANGE, or raise MAX_OUTPUT_GB.")

    #%% Stream the cube to the point-cloud file
    n_written = 0
    counts = {}
    # Read contiguous blocks of traces, skipping blocks with no selected trace
    # (whole skipped lines when INLINE_STEP > 1 on an inline-sorted cube).
    block_starts = np.unique(sel_traces // TRACES_PER_CHUNK) * TRACES_PER_CHUNK
    tmp_path = OUT_PATH + ".partial"
    with open(tmp_path, "w", newline="\n") as out:
        if WRITE_HEADER:
            out.write(DELIMITER.join(["x", "y", "z", value_name]) + "\n")
        last_pct = -1
        for bi, a in enumerate(block_starts):
            a = int(a)
            b = min(a + TRACES_PER_CHUNK, n_traces)
            rows = np.flatnonzero(trace_sel[a:b])
            block = f.trace.raw[a:b][rows][:, s_lo:s_hi][:, sample_idx_rel]
            m = point_mask(block, kind, keep_codes)
            ti, si = np.nonzero(m)
            if ti.size:
                tr = a + rows[ti]
                vals = block[ti, si]
                pts = np.column_stack([xy[tr, 0], xy[tr, 1], z_out[si], vals])
                np.savetxt(out, pts, fmt=fmt)
                n_written += ti.size
                if kind == "class":
                    u, c = np.unique(vals, return_counts=True)
                    for code, cnt in zip(u, c):
                        counts[int(code)] = counts.get(int(code), 0) + int(cnt)
            pct = int(100 * (bi + 1) / len(block_starts))
            if pct >= last_pct + 5 or pct == 100:
                print(f"  {pct:3d}%  {n_written:,} points  ({time.time() - t0:.0f} s)")
                last_pct = pct
    os.replace(tmp_path, OUT_PATH)
finally:
    f.close()

print(f"\nWrote {n_written:,} points to {OUT_PATH} "
      f"({os.path.getsize(OUT_PATH) / 1e9:.2f} GB, {time.time() - t0:.0f} s).")
print(f"Columns: x y {'-' if Z_NEGATIVE_DOWN else ''}z {value_name}"
      f"{' (z written negative-down)' if Z_NEGATIVE_DOWN else ''}.")
if kind == "class" and counts:
    print("Points per class:")
    for code in sorted(counts):
        print(f"  {code} = {class_label(code):<20s} {counts[code]:>14,}")
