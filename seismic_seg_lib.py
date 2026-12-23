# =============================================================================
#  seismic_seg_lib.py
#  Library for pixel-wise, N-class facies/lithology segmentation of 2D
#  seismic sections.
#
#  The class scheme is NOT hardcoded. The host application defines it at
#  runtime by calling configure_classes() with a name, colour and index for
#  each class, and flagging which of them are "minority" classes for the
#  purposes of the selection metric, oversampling and Dice loss. See the
#  CLASS SCHEME section below. Nothing in this file executes on import
#  beyond installing a placeholder default scheme.
#
#  DESIGN NOTES
#
#  * Labeling is fully manual: a pixel is labeled only if it was explicitly
#    painted, for ANY class, anywhere on the line. Unpainted pixels are
#    ignored, not assumed to be some default class. Every class needs real
#    paint -- there is no "everything else is probably X" fallback, which
#    would inject a systematic bias the model then learns as truth.
#
#  * THERE ARE NO HORIZONS and therefore no zones. roi_mask is simply the
#    whole window -- nothing is geometrically excluded, no class is gated to
#    any region. See CFG.mask_no_data_zones for the only thing that can
#    still exclude a pixel: detected no-data, excluded without ever changing
#    any array's shape. This is deliberate: it keeps the tool usable on any
#    section regardless of what prior interpretation exists for it.
#
#  * Classes that are geometrically related but genuinely distinct (e.g. the
#    same material in two structural settings) should be defined as SEPARATE
#    PAINTED CLASSES rather than derived post-hoc from a geometric rule.
#    Deriving them geometrically requires horizons, and tends to fail on
#    steep structure no matter how it is tuned.
#
#  * Patch selection in SegmentationPatchDataset filters by LABEL density
#    (fraction of the patch that is actually painted), not ROI geometry --
#    with manual labeling those two are not the same thing.
#
#  * Label encoding for training: IGNORE_INDEX (255) = ignore, then 0..N-1
#    for the configured classes in schema order. The napari annotation LAYER
#    uses a different encoding (0 = unset, then 1..N), because napari
#    reserves 0 for "unpainted". SeismicLine.labels() converts between them,
#    dropping anything left at 0 to ignore.
#
#  * Normalization is a clipped z-score over all valid data, never over one
#    class's pixels. Two modes (cfg.normalization): "volume" (default) takes
#    one set of statistics from the whole survey volume (volume_norm_stats)
#    and applies it to every line, keeping the real amplitude differences
#    between lines; "line" takes each line's own statistics
#    (normalize_for_line), which also makes surveys with different raw
#    amplitude ranges comparable.
#
#  * There is no single scalar decision threshold in a multiclass problem,
#    so the operating point is a per-class LOGIT BIAS tuned after training to
#    maximize F1 on the minority classes -- the direct multiclass analogue of
#    tuning a binary threshold away from 0.5.
# =============================================================================

from __future__ import annotations

import os
import json
import gc
import re
import glob
import copy
import shutil
import math
import time
import queue
import threading
import warnings
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import segyio
from scipy import ndimage as ndi

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from matplotlib.colors import ListedColormap, to_rgb

import segmentation_models_pytorch as smp

IGNORE_INDEX = 255

# napari reserves label 0 for "unpainted", so paint values run 1..N while
# training class indices run 0..N-1. The two encodings are deliberately kept
# separate rather than shifted into agreement: conflating them is how an
# off-by-one silently relabels an entire dataset.
PAINT_UNSET = 0


# =============================================================================
#  CLASS SCHEME -- the part a host application configures.
#
#  Call configure_classes() ONCE, before building any line, dataset or model.
#  Everything downstream (colormaps, napari paint values, class weights, the
#  minority-F1 selection metric, per-class probability exports) is derived
#  from what is registered here; nothing is hardcoded to any particular set
#  of names.
#
#      configure_classes([
#          dict(name="Sandstone",  color="#D46A93", index=0),
#          dict(name="Shale",      color="#E8B93B", index=1, minority=True),
#          dict(name="Coal",       color="#A61C1C", index=2, minority=True, target=True),
#          dict(name="Limestone",  color="#4a6fa5", index=3),
#      ])
#
#  Rules enforced by the schema (all violations raise immediately, at
#  configuration time, rather than surfacing later as a wrong-looking map):
#
#    * `index` must be the integers 0..N-1 exactly once each. These indices
#      ARE the network's output channels, so a gap or duplicate would mean a
#      channel that can never be predicted or two classes competing for one.
#      `index` may be omitted entirely, in which case list order is used.
#    * `name` must be unique and non-empty. Names -- not indices -- are what
#      checkpoints record and what cross-scheme resolution matches on, so a
#      duplicate name makes a checkpoint ambiguous to re-load.
#    * `color` must be a hex string. Used for QC figures AND (brightened)
#      for the napari paint layer.
#    * `minority=True` marks a class as rare-by-construction: it is what
#      oversampling, the Dice term, the tuned logit bias and the
#      minority-F1 selection metric all operate on. At least one class must
#      be flagged, or model selection has nothing to select on.
#    * `target=True` (optional, at most one) marks the single class of
#      primary interest, reported on its own alongside the pooled
#      minority-F1 so a good pooled score cannot hide a weak result on the
#      class that actually matters. Defaults to the first minority class.
#
#  WHY MINORITY CLASSES ARE FLAGGED BY HAND rather than detected from pixel
#  counts: rarity in the painted data is not the same thing as rarity in the
#  ground truth. A class can be under-painted simply because it is tedious to
#  paint, and a class can be genuinely rare yet not be what the model is
#  being judged on. Both would be mis-set by an automatic rule. Call
#  paint_summary() after annotating a few lines to check the flags against
#  the real distribution.
# =============================================================================

@dataclass(frozen=True)
class LithologyClass:
    """One class in the segmentation scheme."""
    name: str
    color: str
    index: int
    minority: bool = False
    target: bool = False

    @property
    def paint_value(self):
        """This class's value in the napari annotation layer (index + 1)."""
        return self.index + 1


class ClassScheme:
    """
    The full, validated set of classes, plus every derived lookup the rest
    of the library needs. Immutable once built -- reconfiguring means
    building a new one via configure_classes(), which is deliberately an
    all-at-once operation so a scheme can never be observed half-updated.
    """

    def __init__(self, classes):
        classes = sorted(classes, key=lambda c: c.index)
        self.classes = tuple(classes)
        self.n_classes = len(classes)

        self.names = [c.name for c in classes]
        self.colors = [c.color for c in classes]
        self.minority_classes = tuple(c.index for c in classes if c.minority)
        self.majority_classes = tuple(c.index for c in classes if not c.minority)

        targets = [c.index for c in classes if c.target]
        self.target_class = targets[0] if targets else self.minority_classes[0]

        self.paint_to_class = {c.paint_value: c.index for c in classes}
        self.class_to_paint = {c.index: c.paint_value for c in classes}
        self.paint_names = {PAINT_UNSET: "unset"}
        self.paint_names.update({c.paint_value: c.name for c in classes})

        self.cmap = ListedColormap(self.colors)
        self.norm_kw = dict(vmin=-0.5, vmax=self.n_classes - 0.5)

        # napari's own label-colour auto-assignment does not guarantee that
        # hues are spread apart -- it can put several classes into visually
        # similar shades, defeating the point of colour-coding while
        # painting. So the paint palette is derived from the QC colours
        # rather than left to napari, and saturated/brightened on the way:
        # on-screen painting benefits from more vivid colours than a printed
        # figure needs, and the shift keeps each class recognisably "the
        # same colour" in both views without the QC figure having to use
        # screen-bright colours it doesn't want.
        self.napari_paint_colors = {
            c.paint_value: _brighten_hex(c.color) for c in classes
        }

    # --- lookups --------------------------------------------------------------

    def index_of(self, name):
        """Class index for a name. Raises with the valid options listed."""
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(
                f"No class named {name!r} in the configured scheme. "
                f"Configured: {self.names}") from None

    def name_of(self, index):
        return self.names[index]

    def get(self, name):
        return self.classes[self.index_of(name)]

    def is_minority(self, index):
        return index in self.minority_classes

    def describe(self):
        """One printable line per class -- what got configured, in order."""
        out = []
        for c in self.classes:
            tags = []
            if c.minority:
                tags.append("minority")
            if c.index == self.target_class:
                tags.append("TARGET")
            suffix = f"  [{', '.join(tags)}]" if tags else ""
            out.append(f"  {c.index}  {c.name:<24s} {c.color}  paint={c.paint_value}{suffix}")
        return "\n".join(out)


def _brighten_hex(hex_color, factor=0.55):
    """
    Push a colour toward its own saturated, bright version for on-screen
    painting. Moves each channel a fraction of the way to the brightest
    colour with the same hue, so relative hue ordering is preserved and two
    classes that were distinguishable in the QC palette stay distinguishable
    here.
    """
    r, g, b = to_rgb(hex_color)
    peak = max(r, g, b) or 1.0
    scale = 1.0 / peak
    r2, g2, b2 = (min(1.0, v + (v * scale - v) * factor) for v in (r, g, b))
    return "#{:02x}{:02x}{:02x}".format(int(r2 * 255), int(g2 * 255), int(b2 * 255))


def _validate_hex(color, name):
    if not isinstance(color, str):
        raise TypeError(f"Class {name!r}: color must be a string like '#A61C1C', got {color!r}.")
    c = color.strip()
    if not c.startswith("#") or len(c) not in (4, 7):
        raise ValueError(
            f"Class {name!r}: color must be a hex string like '#A61C1C' or '#A11', got {color!r}.")
    try:
        int(c.lstrip("#"), 16)
    except ValueError:
        raise ValueError(f"Class {name!r}: color {color!r} is not valid hexadecimal.") from None
    return c


def build_class_scheme(class_defs):
    """
    Validate a list of class definitions and return a ClassScheme.

    class_defs: list of dicts (or LithologyClass instances, or
    (name, color) / (name, color, index) tuples). Recognised dict keys:
    name, color, index, minority, target.

    Validation is strict and happens here, at configuration time, because
    every failure mode this catches is one that would otherwise show up much
    later as a plausible-looking but wrong result: a duplicate index means
    two classes share an output channel; a missing index means a channel the
    model can never be trained to use; no minority flag means the selection
    metric silently has nothing to average.
    """
    parsed = []
    for i, d in enumerate(class_defs):
        if isinstance(d, LithologyClass):
            parsed.append(d)
            continue
        if isinstance(d, (tuple, list)):
            name, color = d[0], d[1]
            idx = d[2] if len(d) > 2 else None
            d = dict(name=name, color=color, index=idx)
        if not isinstance(d, dict):
            raise TypeError(
                f"Class definition {i} must be a dict, tuple or LithologyClass, got {type(d).__name__}.")

        name = str(d.get("name", "")).strip()
        if not name:
            raise ValueError(f"Class definition {i} has no name.")
        color = _validate_hex(d.get("color"), name)
        idx = d.get("index")
        idx = i if idx is None else int(idx)
        parsed.append(LithologyClass(
            name=name, color=color, index=idx,
            minority=bool(d.get("minority", False)),
            target=bool(d.get("target", False)),
        ))

    if not parsed:
        raise ValueError("At least one class must be defined.")

    names = [c.name for c in parsed]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(
            f"Duplicate class name(s): {sorted(dupes)}. Names must be unique -- checkpoints "
            f"record class NAMES, and cross-scheme resolution matches on them, so a duplicate "
            f"makes a saved model ambiguous to re-load.")

    indices = sorted(c.index for c in parsed)
    expected = list(range(len(parsed)))
    if indices != expected:
        raise ValueError(
            f"Class indices must be exactly {expected} (one each, no gaps), got {indices}. "
            f"These indices are the network's output channels: a gap means a channel nothing "
            f"can ever be trained into, a duplicate means two classes competing for one.")

    if not any(c.minority for c in parsed):
        raise ValueError(
            "No class was flagged minority=True. At least one is required: the selection "
            "metric (minority F1), the oversampler, the Dice term and the tuned logit bias "
            "all operate on the minority set, and with an empty set model selection has "
            "nothing to select on.")

    n_targets = sum(c.target for c in parsed)
    if n_targets > 1:
        raise ValueError(
            f"{n_targets} classes flagged target=True; at most one is allowed. The target is "
            f"the single class reported on its own alongside the pooled minority F1.")
    target_cls = next((c for c in parsed if c.target), None)
    if target_cls is not None and not target_cls.minority:
        raise ValueError(
            f"Class {target_cls.name!r} is flagged target=True but not minority=True. The "
            f"target class must be in the minority set -- target_f1 is reported against the "
            f"pooled minority score, and the bias tuner only adjusts minority classes.")

    return ClassScheme(parsed)


# --- the active scheme -------------------------------------------------------
#
# Module-level names are REBUILT by configure_classes() rather than being
# constants. Drivers therefore must reference them through the module
# (`L.N_CLASSES`), never import them by value (`from lib import N_CLASSES`)
# -- the latter would capture whatever the placeholder default was at import
# time and never see the configured scheme. For the same reason, no function
# in this library takes N_CLASSES or MINORITY_CLASSES as a DEFAULT ARGUMENT
# value: default arguments are bound once at def-time, which would freeze the
# placeholder scheme into every signature. They take None and resolve against
# the live scheme inside the call.

SCHEME = None
CLASS_NAMES = []
N_CLASSES = 0
MINORITY_CLASSES = ()
TARGET_CLASS = 0
PAINT_NAMES = {}
PAINT_TO_CLASS = {}
NAPARI_PAINT_COLORS = {}
CLASS_CMAP = None
CLASS_NORM_KW = {}


def configure_classes(class_defs, verbose=True):
    """
    Install the class scheme for this session. Call once, before building
    lines, datasets or models.

    Returns the ClassScheme. Also refreshes the module-level convenience
    names (CLASS_NAMES, N_CLASSES, MINORITY_CLASSES, TARGET_CLASS,
    CLASS_CMAP, the paint lookups) that the rest of the library and the
    driver scripts read.

    Safe to call again to switch schemes, but anything already built under
    the previous one -- prepared lines, datasets, a loaded model -- is NOT
    retroactively updated and will still be using the old indices. Configure
    first, build second.
    """
    global SCHEME, CLASS_NAMES, N_CLASSES, MINORITY_CLASSES, TARGET_CLASS
    global PAINT_NAMES, PAINT_TO_CLASS, NAPARI_PAINT_COLORS, CLASS_CMAP, CLASS_NORM_KW

    scheme = build_class_scheme(class_defs)

    SCHEME = scheme
    CLASS_NAMES = list(scheme.names)
    N_CLASSES = scheme.n_classes
    MINORITY_CLASSES = scheme.minority_classes
    TARGET_CLASS = scheme.target_class
    PAINT_NAMES = dict(scheme.paint_names)
    PAINT_TO_CLASS = dict(scheme.paint_to_class)
    NAPARI_PAINT_COLORS = dict(scheme.napari_paint_colors)
    CLASS_CMAP = scheme.cmap
    CLASS_NORM_KW = dict(scheme.norm_kw)

    if verbose:
        print(f"Class scheme configured -- {scheme.n_classes} classes:")
        print(scheme.describe())
        print(f"  minority set (drives selection metric, oversampling, Dice, bias tuning): "
              f"{[scheme.names[c] for c in scheme.minority_classes]}")
        print(f"  target class (reported separately): {scheme.names[scheme.target_class]}")
    return scheme


def require_scheme():
    """
    Return the active scheme, or raise a message that says what to do. Used
    by anything that cannot meaningfully run without knowing the classes --
    better than an AttributeError on a None thirty frames deeper.
    """
    if SCHEME is None:
        raise RuntimeError(
            "No class scheme configured. Call configure_classes([...]) before building "
            "lines, datasets or models -- see the CLASS SCHEME section in this module.")
    return SCHEME


def resolve_n_classes(n_classes=None):
    """n_classes if given, else the active scheme's count."""
    return require_scheme().n_classes if n_classes is None else n_classes


def resolve_minority(classes=None):
    """`classes` if given, else the active scheme's minority set."""
    return require_scheme().minority_classes if classes is None else tuple(classes)


def class_index(name):
    """Public lookup: class index for a configured class name."""
    return require_scheme().index_of(name)


def class_name(index):
    """Public lookup: configured class name for a class index."""
    return require_scheme().name_of(index)


# A neutral placeholder so that importing this module and poking at it
# interactively doesn't immediately raise. It is NOT a suggestion of a real
# scheme -- it exists so `import` is side-effect-free and the error you get
# for forgetting to configure is the explicit one from require_scheme(),
# raised at the point of use, rather than an import-time failure.
_PLACEHOLDER_CLASSES = [
    dict(name="Class_0", color="#4a6fa5", index=0),
    dict(name="Class_1", color="#A61C1C", index=1, minority=True, target=True),
]


# =============================================================================
#  Shared plotting -- one definition, used by the training script AND any
#  prediction-only script, so a fixed colour always means the same class
#  everywhere and the two scripts cannot drift out of visual sync.
# =============================================================================

# --- seismic display colormap -------------------------------------------------
# How the SEISMIC AMPLITUDE is drawn (napari while painting, and every QC
# figure). Display only -- has no effect on training, normalization or
# predictions, and is not stored in checkpoints.
#
#   "gray"         black (negative) -> white (positive). The original look.
#   "petrel"       Petrel's "Seismic (default)" colour table: pale cyan ->
#                  blue (negative), grey (zero), brown -> red -> orange ->
#                  yellow (positive). Grey sits exactly at zero amplitude
#                  because the display limits are always symmetric
#                  (+/- SEISMIC_DISPLAY_LIMIT).
#                  "yellow_blue" is accepted as another name for it.
#
# Pick it once per session with set_seismic_colormap(); everything that draws
# seismic asks seismic_cmap() / napari_seismic_colormap() for the current one.
SEISMIC_COLORMAP_STYLES = ("gray", "petrel")
SEISMIC_COLORMAP = "gray"

_PETREL_SEISMIC_STOPS = [
    # Petrel's "Seismic (default)" colours, but spread LINEARLY across the
    # range (Petrel's own table uses a non-linear gradient that saturates
    # almost every reflector on z-scored data). Colour now builds up
    # gradually away from zero: ordinary reflectors are grey-brown /
    # grey-blue, strong ones red / deep blue, only the strongest yellow /
    # pale cyan. Position 0 = -limit, 0.5 = zero, 1 = +limit.
    (0.000, "#a0ffff"),   # strongest negative: pale cyan
    (0.080, "#5182df"),   # light blue
    (0.190, "#0305c1"),   # deep blue
    (0.300, "#474754"),   # dark grey-blue
    (0.380, "#797979"),   # dark grey
    (0.500, "#c8c8c8"),   # zero: light grey
    (0.620, "#9c9071"),   # grey-brown
    (0.720, "#624703"),   # dark olive-brown
    (0.820, "#c41100"),   # red
    (0.910, "#e69b00"),   # orange
    (1.000, "#ffff00"),   # strongest positive: yellow
]

# Display limits, in the normalized amplitude units the model sees (the
# seismic is z-scored -- whole cube or per line, see cfg.normalization --
# and clipped at clip_percentile, so values rarely exceed about +/-3.5). Colours run from -limit to +limit; anything
# beyond is drawn in the end colour. RAISE it for less contrast (fewer
# reflectors reach red/blue), LOWER it for more. Set with
# set_seismic_display_limit(); napari's own contrast slider on the Seismic
# layer also works live while painting.
SEISMIC_DISPLAY_LIMIT = 3.0


def _seismic_style(style):
    """Normalise a style name ('Grey', 'yellow_blue', ...) or raise."""
    style = str(style).lower().replace("-", "_").replace(" ", "_")
    style = {"grey": "gray", "yellow_blue": "petrel", "seismic": "petrel"}.get(style, style)
    if style not in SEISMIC_COLORMAP_STYLES:
        raise ValueError(f"seismic colormap must be one of {SEISMIC_COLORMAP_STYLES}, got {style!r}")
    return style


def set_seismic_colormap(style):
    """Choose how seismic is drawn everywhere: 'gray' or 'petrel'."""
    global SEISMIC_COLORMAP
    SEISMIC_COLORMAP = _seismic_style(style)
    return SEISMIC_COLORMAP


def set_seismic_display_limit(limit):
    """Set the +/- amplitude range the seismic colours span (see SEISMIC_DISPLAY_LIMIT)."""
    global SEISMIC_DISPLAY_LIMIT
    limit = float(limit)
    if not limit > 0:
        raise ValueError(f"seismic display limit must be > 0, got {limit}")
    SEISMIC_DISPLAY_LIMIT = limit
    return limit


def seismic_imshow_kw():
    """cmap/vmin/vmax for ax.imshow(seismic, **seismic_imshow_kw(), ...)."""
    return dict(cmap=seismic_cmap(), vmin=-SEISMIC_DISPLAY_LIMIT, vmax=SEISMIC_DISPLAY_LIMIT)


def seismic_cmap(style=None):
    """Matplotlib colormap for seismic amplitude (current style unless given)."""
    style = _seismic_style(style or SEISMIC_COLORMAP)
    if style == "gray":
        return "gray"
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("petrel_seismic", _PETREL_SEISMIC_STOPS)


def napari_seismic_colormap(style=None):
    """
    The same colormap for napari's image layer. Falls back to 'gray' (with a
    message) if this napari version can't take a custom colormap, so painting
    is never blocked by a display setting.
    """
    style = _seismic_style(style or SEISMIC_COLORMAP)
    if style == "gray":
        return "gray"
    try:
        from napari.utils.colormaps import Colormap
        controls = [p for p, _ in _PETREL_SEISMIC_STOPS]
        colors = [(*to_rgb(c), 1.0) for _, c in _PETREL_SEISMIC_STOPS]
        return Colormap(colors=colors, controls=controls, name="petrel_seismic")
    except Exception as e:
        print(f"  (napari couldn't take the Petrel seismic colormap: {e} -- using gray)")
        return "gray"


def imshow_classes(ax, arr, roi_mask=None, aspect="auto", **kw):
    """Show a class-index array with the configured colormap; IGNORE -> blank."""
    require_scheme()
    disp = np.where(arr == IGNORE_INDEX, np.nan, arr).astype(float)
    if roi_mask is not None:
        disp = np.where(roi_mask, disp, np.nan)
    return ax.imshow(disp, cmap=CLASS_CMAP, aspect=aspect, interpolation="nearest",
                     **CLASS_NORM_KW, **kw)


def overlay_classes(ax, seismic, pred, roi_mask, aspect="auto", alpha=0.45, vmin=None, vmax=None):
    """
    Seismic (in the current seismic colormap, see set_seismic_colormap) with
    the predicted classes drawn translucently on top, in the same configured
    colours as imshow_classes. Outside the ROI (and at IGNORE pixels) the
    overlay is fully transparent, so only the seismic shows there -- the
    overlay never obscures anything the model wasn't asked to classify.
    """
    scheme = require_scheme()
    vmin = -SEISMIC_DISPLAY_LIMIT if vmin is None else vmin
    vmax = SEISMIC_DISPLAY_LIMIT if vmax is None else vmax
    ax.imshow(seismic, cmap=seismic_cmap(), aspect=aspect, vmin=vmin, vmax=vmax)
    valid = roi_mask & (pred != IGNORE_INDEX)
    rgba = np.zeros((*pred.shape, 4), dtype=float)
    for k in range(scheme.n_classes):
        rgb = to_rgb(scheme.colors[k])
        m = valid & (pred == k)
        rgba[m, 0], rgba[m, 1], rgba[m, 2], rgba[m, 3] = rgb[0], rgb[1], rgb[2], alpha
    ax.imshow(rgba, aspect=aspect)


def load_oriented_seismic(filepath):
    """Read a SEG-Y line and return (n_samples, n_traces) float32."""
    with segyio.open(filepath, mode="r", ignore_geometry=True) as f:
        raw = f.trace.raw[:]              # segyio returns (n_traces, n_samples)
        n_samples = len(f.samples)
    seismic = raw if (raw.shape[0] == n_samples and raw.shape[1] != n_samples) else raw.T
    return np.ascontiguousarray(seismic.astype(np.float32))


def get_segy_z_info(filepath):
    """Return (z_start, sample_interval, n_samples) from the SEG-Y sample axis."""
    with segyio.open(filepath, mode="r", ignore_geometry=True) as f:
        samples = np.asarray(f.samples, dtype=np.float64)
    dz = float(samples[1] - samples[0]) if len(samples) > 1 else 4.0
    return float(samples[0]), dz, len(samples)


def mean_trace_spacing(trace_xy):
    """Mean distance between consecutive traces -- robust to a line with any curvature."""
    if len(trace_xy) < 2:
        return 1.0
    return float(np.linalg.norm(np.diff(trace_xy, axis=0), axis=1).mean())


def extract_trace_coordinates(filepath,
                              x_key=segyio.TraceField.CDP_X,
                              y_key=segyio.TraceField.CDP_Y,
                              verbose=True):
    """Real-world (X, Y) per trace with the SEG-Y coordinate scalar applied."""
    with segyio.open(filepath, mode="r", ignore_geometry=True) as f:
        raw_x = f.attributes(x_key)[:]
        raw_y = f.attributes(y_key)[:]
        scalars = f.attributes(segyio.TraceField.SourceGroupScalar)[:]

        if np.all(raw_x == 0) and np.all(raw_y == 0):
            raw_x = f.attributes(segyio.TraceField.SourceX)[:]
            raw_y = f.attributes(segyio.TraceField.SourceY)[:]
            if verbose:
                print("    CDP_X/Y empty -> using SourceX/SourceY")

        mult = np.ones(len(scalars), dtype=np.float64)
        mult[scalars < 0] = 1.0 / np.abs(scalars[scalars < 0])
        mult[scalars > 0] = scalars[scalars > 0].astype(np.float64)
        xy = np.column_stack([raw_x * mult, raw_y * mult])

    if verbose:
        span = np.hypot(*(xy[-1] - xy[0]))
        print(f"    {len(xy)} traces, line length ~{span:.0f} m "
              f"({span / max(len(xy) - 1, 1):.1f} m/trace)")
    return xy


def open_volume(path, iline_byte=189, xline_byte=193):
    """
    Open a 3D SEG-Y volume with inline/crossline geometry, for repeated line
    reads (build_line_from_volume, compute_volume_norm_stats) without
    reopening the file for every line. Use as a context manager:
    `with L.open_volume(path) as f: ...`.

    iline_byte/xline_byte default to the SEG-Y rev1 standard locations
    (189, 193). If segyio can't infer a regular 3D grid from THOSE bytes --
    common on an extracted/re-exported subset volume that didn't carry the
    original header assignments -- see diagnose_volume_geometry() to find
    out what's actually in the file's headers before guessing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"3D volume not found: {path}")
    if os.path.isdir(path):
        raise IsADirectoryError(
            f"{path} is a folder, not a SEG-Y file -- point predict_volume_path at the "
            f"actual .sgy/.segy file inside it, not the folder containing it.")
    try:
        return segyio.open(path, mode="r", iline=iline_byte, xline=xline_byte)
    except PermissionError as e:
        raise PermissionError(
            f"Could not open {path} for reading (permission denied). This is usually one "
            f"of: (1) the file is still open in Petrel or another program -- close it "
            f"there and retry; (2) antivirus is scanning or has locked the file -- wait a "
            f"moment and retry; (3) you don't have read access to this location (common on "
            f"a restricted network drive) -- check with whoever manages that drive.") from e
    except RuntimeError as e:
        if "sorting" not in str(e).lower():
            raise
        raise RuntimeError(
            f"segyio could not find a regular inline/crossline grid in {os.path.basename(path)} "
            f"using bytes {iline_byte}/{xline_byte} (the SEG-Y rev1 standard locations). This "
            f"usually means the file's trace headers don't carry inline/crossline numbers "
            f"there -- common on an EXTRACTED or re-exported subset volume (the exporting tool "
            f"may not have copied the original header assignments over). Run "
            f"L.diagnose_volume_geometry({path!r}) to check the 3 most common byte locations "
            f"first; if none of those pan out, L.scan_header_fields_for_geometry({path!r}) "
            f"sweeps all 91 standard header fields for anything that looks like real geometry. "
            f"Then pass the right byte locations as CFG.iline_byte/CFG.xline_byte if they're "
            f"not at 189/193. Original segyio error: {e}") from e


def diagnose_volume_geometry(path, n_traces=10, n_spread=12):
    """
    Print the raw trace-header values at a handful of BYTE LOCATIONS that
    commonly carry inline/crossline numbers -- use this when open_volume()
    fails to find sorting, to see WHY without needing to know segyio
    internals.

    Checks two things, since either alone can be misleading:
      - the first `n_traces` CONSECUTIVE traces: good for seeing the
        fine-grained pattern (does it increment every trace, every few?)
      - `n_spread` traces sampled EVENLY ACROSS THE WHOLE FILE: necessary
        on a large sorted volume, where inline (or crossline) can go
        unchanged for thousands of consecutive traces even though the
        field is completely real -- checking only the first few traces
        from the start can show "all the same" and look exactly like a
        genuinely empty field, when it isn't. The spread sample is what
        actually tells the difference apart.

    What to look for: real inline/crossline numbers look like a handful of
    distinct integers changing in a coherent, grid-like pattern across the
    spread sample -- not all zero, and not one constant across the WHOLE
    file (a constant across the first 10 consecutive traces alone doesn't
    mean anything; a constant across the spread sample does).

    If NONE of the columns vary across the spread sample, the file likely
    doesn't carry inline/crossline in its trace headers at all, and this
    pipeline's inline/crossline-based reading (build_line_from_volume,
    predict_from_volume) cannot be used on it regardless of which bytes
    are chosen -- check with whoever produced this extract whether the
    original volume (with headers intact) is available instead.

    This is a diagnostic printout only -- it does NOT guess or pick bytes
    for you. Confirm with whoever built the file before trusting a column
    that merely "looks like numbers."
    """
    candidates = [(189, 193, "SEG-Y rev1 standard (INLINE_3D/CROSSLINE_3D)"),
                 (9, 13, "original trace/field record numbers (sometimes repurposed)"),
                 (17, 21, "energy source point / CDP number (sometimes repurposed)")]
    with segyio.open(path, mode="r", ignore_geometry=True) as f:
        total = f.tracecount
        first_idx = list(range(min(n_traces, total)))
        spread_idx = sorted(set(int(round(i * (total - 1) / max(n_spread - 1, 1)))
                                for i in range(min(n_spread, total))))
        print(f"{os.path.basename(path)}: {total} trace(s) total.\n")
        for ib, xb, label in candidates:
            print(f"  bytes {ib}/{xb} -- {label}")
            il_first = [f.header[i][ib] for i in first_idx]
            xl_first = [f.header[i][xb] for i in first_idx]
            print(f"    first {len(first_idx)} consecutive  -- iline: {il_first}")
            print(f"    {'':>{15 + len(str(len(first_idx)))}}  xline: {xl_first}")
            il_spread = [f.header[i][ib] for i in spread_idx]
            xl_spread = [f.header[i][xb] for i in spread_idx]
            print(f"    spread across all {total}  -- iline: {il_spread}")
            print(f"    {'':>{15 + len(str(total))}}  xline: {xl_spread}")
            varies = len(set(il_spread)) > 1 or len(set(xl_spread)) > 1
            print(f"    {'-> VARIES across the file (candidate)' if varies else '-> constant everywhere -- not a real geometry field'}")
            print()


def scan_header_fields_for_geometry(path, n_spread=200, top_n=12):
    """
    Sweep EVERY standard SEG-Y trace header field (91 of them, not just the
    3 common candidates diagnose_volume_geometry() checks) looking for
    ones that could plausibly be real inline/crossline geometry, when the
    common locations come back empty.

    Samples `n_spread` traces evenly across the WHOLE file (same reasoning
    as diagnose_volume_geometry: a field can go unchanged for thousands of
    consecutive traces and still be real). For each field, reports:
      - distinct: how many different values appear in the sample
      - cycles: whether the value ever DECREASES across the sample -- the
        real signature of a genuine crossline number, which resets back to
        its starting range every time you move to a new inline. A field
        that only ever increases, never resets, is much more likely a
        plain sequential trace/CDP counter wearing a geometry-sounding
        name than real crossline.

    This is a SWEEP, not an answer -- it surfaces candidates, it doesn't
    pick one. Cross-check whatever looks promising against any inline/
    crossline range you already know for this survey (from Petrel, or
    whoever built the original volume before it was extracted) before
    trusting it. A field that "cycles" is a much stronger candidate than
    one that merely "varies", but neither is proof.
    """
    field_bytes = sorted({(name, getattr(segyio.TraceField, name)) for name in dir(segyio.TraceField)
                          if not name.startswith("_")
                          and isinstance(getattr(segyio.TraceField, name), int)},
                         key=lambda x: x[1])
    with segyio.open(path, mode="r", ignore_geometry=True) as f:
        total = f.tracecount
        idx = sorted(set(int(round(i * (total - 1) / max(n_spread - 1, 1)))
                         for i in range(min(n_spread, total))))
        print(f"{os.path.basename(path)}: sweeping {len(field_bytes)} standard header fields "
              f"across {len(idx)} traces spread over all {total}...\n")
        results = []
        for name, byte in field_bytes:
            vals = [f.header[i][byte] for i in idx]
            n_unique = len(set(vals))
            if n_unique <= 1:
                continue
            diffs = [b - a for a, b in zip(vals, vals[1:])]
            cycles = any(d < 0 for d in diffs)
            results.append((name, byte, n_unique, cycles, vals[:8]))

    results.sort(key=lambda r: (not r[3], -r[2]))
    if not results:
        print("Nothing varies ANYWHERE in the standard header fields, across the whole file.")
        print("This file's trace headers very likely carry no usable geometry at all -- the")
        print("original (pre-extraction) volume, if you have access to it, is the more")
        print("promising path, rather than continuing to search this file's headers.")
        return results

    print(f"{'byte':>5}  {'field name':<32} {'distinct':>8}  {'cycles':>6}  first values")
    for name, byte, nu, cyc, sample in results[:top_n]:
        print(f"{byte:>5}  {name:<32} {nu:>8}  {str(cyc):>6}  {sample}")
    print("\ncycles=True is the stronger signal (real crossline resets per inline; a plain")
    print("counter never does) -- but confirm against a known inline/crossline range for")
    print("this survey before trusting any of these.")
    return results


def confirm_line_structure(path, candidate_byte=1, n_check=3, context=3,
                           xy_bytes=(73, 77)):
    """
    Confirm (or refute) a candidate "resets per line" field found by
    scan_header_fields_for_geometry(), by looking at CONSECUTIVE traces
    around a few actual reset points -- a spread sample can show a
    plausible-looking pattern that isn't real; this checks it properly.

    For each of the first `n_check` places the candidate field decreases,
    prints `context` traces on either side, showing the candidate field
    AND SourceX/SourceY (or whichever xy_bytes) side by side. What
    confirms a genuine line boundary: the candidate resets to a small
    value AND SourceX/SourceY shift noticeably right at that same point
    (moving to a physically different line) -- not just the candidate
    field alone, which could reset for an unrelated reason.

    candidate_byte=1 (TRACE_SEQUENCE_LINE) is the default since the SEG-Y
    standard defines that field as exactly this: trace position within
    line, resetting at each new line.
    """
    with segyio.open(path, mode="r", ignore_geometry=True) as f:
        total = f.tracecount
        print(f"{os.path.basename(path)}: scanning for reset points in byte "
              f"{candidate_byte}, first {min(total, 2_000_000)} traces...")
        prev = None
        resets = []
        scan_limit = min(total, 2_000_000)
        for i in range(scan_limit):
            v = f.header[i][candidate_byte]
            if prev is not None and v < prev:
                resets.append(i)
                if len(resets) >= n_check:
                    break
            prev = v
        if not resets:
            print(f"No reset found in the first {scan_limit} traces -- either this field "
                  f"doesn't actually reset, or a reset happens later than scanned here.")
            return []

        line_lengths = [resets[0]] + [b - a for a, b in zip(resets, resets[1:])]
        print(f"Found {len(resets)} reset point(s) at trace indices {resets}")
        print(f"Line length(s) leading up to each reset: {line_lengths}\n")

        ib, xb = xy_bytes
        for r in resets:
            lo, hi = max(0, r - context), min(total, r + context + 1)
            print(f"  around reset at trace {r}:")
            print(f"    {'trace':>8} {'byte'+str(candidate_byte):>10} "
                 f"{'byte'+str(ib):>12} {'byte'+str(xb):>12}")
            for i in range(lo, hi):
                hdr = f.header[i]
                marker = "  <- RESET" if i == r else ""
                print(f"    {i:>8} {hdr[candidate_byte]:>10} {hdr[ib]:>12} {hdr[xb]:>12}{marker}")
            print()
        print("If SourceX/SourceY shift noticeably right at the RESET line, that's real "
              "confirmation -- a coincidental or spurious reset in the candidate field alone "
              "wouldn't line up with an actual position change too.")
        return resets


def _read_line_from_open_volume(f, axis, number):
    """
    Core line-read logic given an ALREADY-OPEN segyio geometry handle (see
    open_volume). Returns (seismic_2d, trace_xy, z_start, dz, n_samples,
    varying_axis_numbers) -- the last is the true inline (or crossline)
    number of each trace along this line, needed to write correct headers if
    the line is later exported (see export_volume_line_segy); it's just
    f.xlines (for an inline read) or f.ilines (for a crossline read), already
    known from the geometry, not re-derived per trace.
    """
    if axis not in ("inline", "crossline"):
        raise ValueError(f"axis must be 'inline' or 'crossline', got {axis!r}")

    z_start = float(f.samples[0])
    dz = float(f.samples[1] - f.samples[0]) if len(f.samples) > 1 else 4.0
    n_samples = len(f.samples)

    available = f.ilines if axis == "inline" else f.xlines
    if number not in available:
        raise ValueError(f"{axis} {number} not present (available: "
                         f"{available.min()}..{available.max()}).")

    data = f.iline[number] if axis == "inline" else f.xline[number]
    seismic_2d = np.ascontiguousarray(data.T.astype(np.float32))   # (n_samples, n_traces)
    varying_axis_numbers = np.asarray(f.xlines if axis == "inline" else f.ilines)

    def _headers():
        return f.header.iline[number] if axis == "inline" else f.header.xline[number]

    raw_x = np.array([h[segyio.TraceField.CDP_X] for h in _headers()], dtype=np.float64)
    raw_y = np.array([h[segyio.TraceField.CDP_Y] for h in _headers()], dtype=np.float64)
    if np.all(raw_x == 0) and np.all(raw_y == 0):
        raw_x = np.array([h[segyio.TraceField.SourceX] for h in _headers()], dtype=np.float64)
        raw_y = np.array([h[segyio.TraceField.SourceY] for h in _headers()], dtype=np.float64)
    scalars = np.array([h[segyio.TraceField.SourceGroupScalar] for h in _headers()],
                       dtype=np.float64)

    mult = np.ones(len(scalars), dtype=np.float64)
    mult[scalars < 0] = 1.0 / np.abs(scalars[scalars < 0])
    mult[scalars > 0] = scalars[scalars > 0]
    trace_xy = np.column_stack([raw_x * mult, raw_y * mult])

    return seismic_2d, trace_xy, z_start, dz, n_samples, varying_axis_numbers


def load_line_from_volume(volume_path_or_handle, axis, number, iline_byte=189, xline_byte=193):
    """
    Extract ONE 2D line directly from a 3D SEG-Y volume -- no separate export
    needed. Used as a live source for 2.5D context neighbors (see
    build_context_stack): rather than requiring every neighbor to be
    individually exported from Petrel ahead of time, this pulls it straight
    out of the full volume the moment it's needed.

    volume_path_or_handle: a file path (opened and closed within this call --
    fine for one-off lookups like a single 2.5D neighbor), or an
    already-open handle from open_volume() (avoids reopening for every call
    -- use this when reading many lines from the same volume, e.g. bulk
    prediction).

    axis: "inline" or "crossline" -- must match segyio's own iline/xline
    terminology (an "inline" section has constant inline number, varying
    crossline; a "crossline" section is the reverse). This is independent of
    whatever you happen to name a CFG.line_axes entry, though naming an axis
    "inline"/"crossline" to match is the least confusing choice.

    number: the inline or crossline number to extract.
    iline_byte/xline_byte: trace header byte locations for INLINE_3D /
    CROSSLINE_3D. 189/193 are the SEG-Y rev1 standard defaults; override only
    if your volume's headers use nonstandard locations. Ignored if a handle
    (not a path) is passed -- the handle was already opened with its own
    byte locations.

    Requires the volume to have populated, regular inline/crossline trace
    headers -- true for a normal Petrel 3D export, not guaranteed for an
    arbitrary SEG-Y. If segyio can't infer geometry, this raises rather than
    silently guessing.

    Returns (seismic_2d, trace_xy, z_start, dz, n_samples), the same shape of
    data load_oriented_seismic + get_segy_z_info + extract_trace_coordinates
    return for a standalone exported line.
    """
    if isinstance(volume_path_or_handle, str):
        with open_volume(volume_path_or_handle, iline_byte, xline_byte) as f:
            seismic_2d, trace_xy, z_start, dz, n_samples, _ = _read_line_from_open_volume(
                f, axis, number)
    else:
        seismic_2d, trace_xy, z_start, dz, n_samples, _ = _read_line_from_open_volume(
            volume_path_or_handle, axis, number)
    return seismic_2d, trace_xy, z_start, dz, n_samples


# -----------------------------------------------------------------------------
#  Cached volume reads for 2.5D neighbours
#
#  Every predicted line needs 2*context_radius neighbour lines. Opening the
#  14 GB volume for each one costs ~0.2 s, and consecutive lines share almost
#  all their neighbours, so without a cache each line is read ~9 times. Here
#  the volume stays open (one handle per file) and recently read lines are
#  kept in RAM (LRU, capped at NEIGHBOR_CACHE_MAX_BYTES), so each neighbour
#  line is read from disk once per pass. Only the amplitude array is read --
#  neighbours never needed their trace coordinates.
# -----------------------------------------------------------------------------
NEIGHBOR_CACHE_MAX_BYTES = int(1.5e9)
_VOLUME_HANDLES = {}
_NEIGHBOR_CACHE = OrderedDict()
_NEIGHBOR_CACHE_BYTES = 0


def read_volume_line_cached(volume_path, axis, number, iline_byte=189, xline_byte=193):
    """
    Raw (n_samples, n_traces) float32 amplitude of one inline/crossline, from
    a kept-open handle and an LRU line cache. The returned array is shared
    with the cache and marked read-only -- copy it before modifying.
    """
    global _NEIGHBOR_CACHE_BYTES
    if axis not in ("inline", "crossline"):
        raise ValueError(f"axis must be 'inline' or 'crossline', got {axis!r}")
    vkey = (os.path.normcase(os.path.abspath(volume_path)), int(iline_byte), int(xline_byte))
    key = (vkey, axis, int(number))
    hit = _NEIGHBOR_CACHE.get(key)
    if hit is not None:
        _NEIGHBOR_CACHE.move_to_end(key)
        return hit

    f = _VOLUME_HANDLES.get(vkey)
    if f is None:
        f = open_volume(volume_path, iline_byte, xline_byte)
        _VOLUME_HANDLES[vkey] = f
    available = f.ilines if axis == "inline" else f.xlines
    if number not in available:
        raise ValueError(f"{axis} {number} not present (available: "
                         f"{available.min()}..{available.max()}).")
    data = f.iline[number] if axis == "inline" else f.xline[number]
    arr = np.ascontiguousarray(data.T.astype(np.float32))
    arr.flags.writeable = False

    _NEIGHBOR_CACHE[key] = arr
    _NEIGHBOR_CACHE_BYTES += arr.nbytes
    while _NEIGHBOR_CACHE_BYTES > NEIGHBOR_CACHE_MAX_BYTES and len(_NEIGHBOR_CACHE) > 1:
        _, old = _NEIGHBOR_CACHE.popitem(last=False)
        _NEIGHBOR_CACHE_BYTES -= old.nbytes
    return arr


def clear_volume_cache():
    """Close the kept-open volume handles and empty the neighbour line cache."""
    global _NEIGHBOR_CACHE_BYTES
    for f in _VOLUME_HANDLES.values():
        try:
            f.close()
        except Exception:
            pass
    _VOLUME_HANDLES.clear()
    _NEIGHBOR_CACHE.clear()
    _NEIGHBOR_CACHE_BYTES = 0


class CubeAccumulator:
    """
    Streams per-line 2D slices into a disk-backed 3D cube instead of holding
    every slice in a Python list and calling np.stack at the end. That
    pattern needs roughly 2x the FINAL cube's size in RAM at the stack step
    (the list of separate arrays and the new stacked array coexist briefly)
    -- fine for a bounded test range, impossible once a whole survey's worth
    of lines makes the cube tens of GB.

    The disk file is SCRATCH, not a deliverable. SEG-Y is the only export
    format this pipeline produces; the memory-map exists purely so a cube
    larger than RAM can be assembled and then streamed into the SEG-Y
    writer. Both the oversized working file and the compacted one are
    deleted automatically -- see finalize() and release().

    Allocates a temporary memory map sized for an upper bound on line count
    (the number of lines requested, before knowing how many will actually
    get built -- some may be skipped), fills it with -1.0 (the same "not
    evaluated" sentinel used everywhere else in this pipeline), and writes
    each line into it as computed. Peak RAM stays roughly O(one line),
    independent of survey size.

    Usage: construct once the first line's shape is known, call add() once
    per successfully-built line in order, call finalize() at the end to get
    a read-only memmap of the COMPACT (built-only) cube. Pass that straight
    to export_volume_cube_segy exactly like an in-memory array -- its
    trace-by-trace indexing streams from disk transparently. Call release()
    once the SEG-Y is written to drop the handle and delete the scratch
    file.
    """
    def __init__(self, upper_bound_n, shape_2d, scratch_path):
        self.scratch_path = scratch_path
        self.compact_path = None
        self.mmap = np.lib.format.open_memmap(
            scratch_path, mode="w+", dtype=np.float32,
            shape=(upper_bound_n,) + tuple(shape_2d))
        self.mmap[:] = -1.0
        self.n_written = 0

    def add(self, slice_2d):
        self.mmap[self.n_written] = slice_2d
        self.n_written += 1

    def finalize(self, compact_path=None):
        """
        Compact the oversized working file down to just the lines actually
        written and return a read-only memmap of the result. The compacted
        file is scratch too and is removed by release().
        """
        if compact_path is None:
            root, ext = os.path.splitext(self.scratch_path)
            compact_path = root + "_compact" + (ext or ".npy")
        self.compact_path = compact_path

        compact = self.mmap[:self.n_written]
        # numpy writes memmap-backed arrays in chunks, not all at once
        np.save(compact_path, compact)
        # Release the working handle explicitly before deleting its file --
        # Windows locks open-mapped files, and `del` alone isn't guaranteed
        # to release it immediately. A failed delete is a disk-space
        # nuisance, not a correctness problem, so it warns rather than
        # raising.
        compact = None
        self.mmap = None
        gc.collect()
        _remove_quietly(self.scratch_path)
        self.cube = np.load(compact_path, mmap_mode="r")
        return self.cube

    def release(self):
        """
        Drop the memmap handle and delete the compacted scratch file. Call
        this after the SEG-Y export is written -- until then the memmap is
        what the writer is streaming from.

        This only clears THIS OBJECT's own reference (self.cube). If the
        caller also kept its own variable pointing at the same array (e.g.
        `cube = acc.finalize()`, then later `for ... in cube: ...` leaving a
        loop variable bound to it too), that reference keeps the file
        locked on Windows regardless of anything done here -- del every
        such variable and call gc.collect() in the CALLER before calling
        release(), or the delete below will keep failing no matter how many
        times _remove_quietly retries it.
        """
        self.cube = None
        gc.collect()
        if self.compact_path:
            _remove_quietly(self.compact_path)
            self.compact_path = None


def _remove_quietly(path, retries=5, delay=0.5):
    """
    Delete a scratch file, warning rather than raising if it's still locked
    after retrying.

    On Windows, a memory-mapped file's OS-level handle isn't always released
    the instant Python's refcount hits zero and gc.collect() runs -- the OS
    (or something else briefly holding it, e.g. antivirus scanning a newly-
    written file) can lag behind by a fraction of a second. A short retry
    loop absorbs exactly that lag; it does nothing on platforms/cases where
    the first attempt already succeeds.
    """
    if not path:
        return
    last_err = None
    for attempt in range(retries):
        try:
            os.remove(path)
            return
        except OSError as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(delay)
    print(f"  (couldn't delete scratch file {path} after {retries} attempts: {last_err} "
         f"-- safe to delete by hand once nothing has it open)")


def export_volume_cube_segy(out_path, cube, axis, numbers, trace_xy_by_number,
                            varying_axis_numbers, z_start, sample_interval,
                            sample_format=5):
    """
    Write a full 3D cube (e.g. an accumulated per-class probability volume)
    as ONE SEG-Y file, built directly from arrays already held in memory --
    no round trip through N separate 2D line files. Same per-trace header
    pattern as export_volume_line_segy, just repeated across every line
    instead of one.

    cube: (n_lines, n_samples_full, n_traces) float32, one row per entry in
    `numbers`, in the SAME order. Build it with -1.0 for anything outside
    the ROI (not 0.0 -- see the Cell 7c comment on why that distinction
    matters for a cube you intend to run connected-component/gap analysis
    on: 0.0 there would silently read as "confirmed absence" rather than
    "never evaluated").

    `numbers` must only contain lines that were actually built (skip
    horizon-uncovered numbers upstream, before calling this -- there's no
    coordinate information available to write a header for a line that was
    never built, so this function doesn't attempt to leave gaps for them).

    trace_xy_by_number: {number: (n_traces, 2) array}, one entry per number
    in `numbers`. varying_axis_numbers: shared across every line (true for
    a regular/rectangular survey) -- the inline numbers if axis is
    "crossline", or vice versa.
    """
    n_lines, n_samples_full, n_traces = cube.shape
    if n_lines != len(numbers):
        raise ValueError(f"cube has {n_lines} lines but {len(numbers)} numbers given.")
    if n_traces != len(varying_axis_numbers):
        raise ValueError(f"cube has {n_traces} traces per line but "
                         f"{len(varying_axis_numbers)} varying-axis numbers given -- "
                         f"did every line in this cube come from the same regular survey?")

    spec = segyio.spec()
    spec.sorting = 2
    spec.format = sample_format
    spec.samples = z_start + np.arange(n_samples_full) * sample_interval
    spec.tracecount = n_lines * n_traces

    # See export_volume_line_segy for why this is needed: spec.samples'
    # array values above only set count/interval for the binary header,
    # the actual start position needs DelayRecordingTime on every trace.
    delay = int(round(z_start))
    if not (-32768 <= delay <= 32767):
        raise ValueError(f"z_start={z_start} rounds to {delay}, outside "
                         f"DelayRecordingTime's signed 16-bit range (-32768..32767 ms) "
                         f"-- would silently wrap and mis-position the whole cube.")

    inline_field, xline_field = segyio.TraceField.INLINE_3D, segyio.TraceField.CROSSLINE_3D

    dt_us = int(round(sample_interval * 1000))
    varying = [int(v) for v in varying_axis_numbers]

    with segyio.create(out_path, spec) as f:
        trace_i = 0
        for li, number in enumerate(numbers):
            # One sequential read of the whole line, transposed in RAM to
            # (n_traces, n_samples) -- reading cube[li, :, j] column by column
            # straight from an on-disk memmap jumps through the file once per
            # trace.
            traces = np.ascontiguousarray(np.asarray(cube[li], dtype=np.float32).T)
            trace_xy = trace_xy_by_number[number]
            cdp_x = [int(round(v)) for v in trace_xy[:, 0]]
            cdp_y = [int(round(v)) for v in trace_xy[:, 1]]
            number = int(number)
            for j in range(n_traces):
                hdr = {
                    segyio.TraceField.TRACE_SEQUENCE_LINE: trace_i + 1,
                    segyio.TraceField.CDP_X: cdp_x[j],
                    segyio.TraceField.CDP_Y: cdp_y[j],
                    segyio.TraceField.SourceGroupScalar: 1,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: dt_us,
                    segyio.TraceField.DelayRecordingTime: delay,
                }
                if axis == "crossline":
                    hdr[inline_field] = varying[j]
                    hdr[xline_field] = number
                else:
                    hdr[inline_field] = number
                    hdr[xline_field] = varying[j]
                f.header[trace_i] = hdr
                f.trace[trace_i] = traces[j]
                trace_i += 1
        f.bin[segyio.BinField.Interval] = dt_us
    return True


def export_section_segy(src_path, out_path, section_full):
    """
    Write a (n_samples_full, n_traces) float array back out as SEG-Y, reusing
    the source file's headers so it drops into Petrel on the same geometry.
    Use for a predicted-class map or a single class's probability map.
    """
    try:
        with segyio.open(src_path, mode="r", ignore_geometry=True) as src:
            spec = segyio.tools.metadata(src)
            with segyio.create(out_path, spec) as dst:
                dst.text[0] = src.text[0]
                dst.bin = src.bin
                dst.header = src.header
                dst.trace = np.ascontiguousarray(section_full.T.astype(np.float32))
        return True
    except Exception as exc:
        print(f"    SEG-Y export failed ({exc}) -- nothing was written for this section.")
        return False


# =============================================================================
#  Line container and preparation
# =============================================================================

@dataclass
class SeismicLine:
    name: str
    path: str
    seismic: np.ndarray          # (H, W) normalized, cropped to the data window
    row_offset: int              # crop offset relative to the full section
    n_samples_full: int
    annot: np.ndarray = None     # (H, W) uint8, PAINT_* encoding
    center: float = 0.0
    scale: float = 1.0
    sample_interval: float = 1.0   # physical size of one row (SEG-Y dz)
    trace_spacing: float = 1.0     # physical size of one column (mean trace pitch)
    clip_limit: float = 1.0        # normalization clip limit, reused for 2.5D neighbor lines
    context: np.ndarray = None     # (n_channels, H, W) if 2.5D is enabled, else None
    trace_xy: np.ndarray = None    # (W, 2) real-world coordinates per trace
    z_start: float = 0.0           # SEG-Y sample axis start (matches sample_interval's units)
    varying_axis_numbers: np.ndarray = None   # only set for volume-sourced lines; see
                                              # export_volume_line_segy
    col_offset: int = 0            # always 0 now (_crop_window no longer trims anything);
                                   # kept as a field since other code reads it unconditionally
    n_traces_full: int = None      # full (uncropped) trace count; None if never computed
    no_data_mask: np.ndarray = None   # (H, W) bool, True = no-data (see detect_no_data_mask
                                      # / CFG.mask_no_data_zones); None if never computed

    def __post_init__(self):
        if self.annot is None:
            self.annot = np.zeros(self.seismic.shape, dtype=np.uint8)

    @property
    def shape(self):
        return self.seismic.shape

    @property
    def roi_mask(self):
        """
        Everywhere that ISN'T detected no-data (see CFG.mask_no_data_zones /
        detect_no_data_mask), or everything in the window if that's off --
        there are no horizons and therefore no geological zones on this
        survey, so no_data_mask is the only thing left that can genuinely
        exclude a pixel. Kept as a property (rather than a plain field)
        because predict_line, normalization, and the export paths all still
        ask a line what its valid region is; that question just has a
        different answer depending on whether no-data detection is on.
        """
        if self.no_data_mask is not None:
            return ~self.no_data_mask
        return np.ones(self.shape, dtype=bool)
        return np.ones(self.shape, dtype=bool)

    def labels(self):
        """
        Build the training label array: IGNORE_INDEX for unpainted, else
        0..N-1 per the configured scheme. Nothing is assumed -- a pixel is
        only ever labeled if it was explicitly painted, and unpainted pixels
        are IGNORED, never defaulted to any class.

        This means EVERY class needs real paint strokes to be learned,
        including the abundant background ones. With no horizons there is
        also no zone gating whatsoever: any class can be painted anywhere,
        and is used exactly as painted.
        """
        y = np.full(self.shape, IGNORE_INDEX, dtype=np.uint8)
        for paint_val, class_idx in PAINT_TO_CLASS.items():
            y[self.annot == paint_val] = class_idx
        return y

    def paint_summary(self):
        """
        Per-class painted pixel counts, plus what fraction of the window has
        been painted at all. With no zones there's nothing to break the
        counts down by -- but the painted fraction is worth watching: every
        unpainted pixel is an IGNORE, so a line that looks fully annotated
        visually can still be contributing far less supervision than
        expected.
        """
        total_px = int(self.annot.size)
        out = {}
        for paint_val, name in PAINT_NAMES.items():
            if paint_val == PAINT_UNSET:
                continue
            n = int((self.annot == paint_val).sum())
            out[name] = dict(total=n, pct_of_window=100.0 * n / max(total_px, 1))
        painted = int((self.annot != PAINT_UNSET).sum())
        out["_painted_total"] = dict(total=painted,
                                     pct_of_window=100.0 * painted / max(total_px, 1))
        return out


def normalize_for_line(seismic, roi_mask, clip_percentile=99.0):
    """
    Percentile-clipped z-score using statistics from the whole ROI. Falls
    back to whole-section statistics if the ROI is empty.

    Using the whole ROI, rather than one class's pixels alone, matters:
    a section can span packages with quite different background amplitude
    character, and statistics taken from one of them would mis-scale the
    rest. Being percentile-based and per-line, this is also invariant to
    absolute amplitude scale -- two surveys whose raw amplitude ranges
    differ by orders of magnitude can be mixed in one training set without
    rescaling either.
    """
    ref = seismic[roi_mask] if roi_mask.any() else seismic.ravel()
    lim = max(float(np.percentile(np.abs(ref), clip_percentile)), 1e-8)
    center = float(np.mean(np.clip(ref, -lim, lim)))
    scale = float(np.std(np.clip(ref, -lim, lim))) + 1e-8
    out = (np.clip(seismic, -lim, lim) - center) / scale
    return out.astype(np.float32), center, scale, lim


def apply_normalization(seismic, center, scale, lim):
    """Apply an ALREADY-COMPUTED normalization (from normalize_for_line) to a
    different array. Used to normalize 2.5D context (neighbor) lines with the
    exact same statistics as the center line, so amplitude means the same
    thing in every channel of a stack -- recomputing stats per-neighbor would
    silently break that comparability."""
    return ((np.clip(seismic, -lim, lim) - center) / scale).astype(np.float32)


def parse_line_number(path, regex):
    """
    Extract an integer line number from a filename using `regex` (one
    capturing group). Returns None if it doesn't match. Single-axis helper;
    parse_line_axis is what build_context_stack actually uses.
    """
    m = re.search(regex, os.path.basename(path))
    return int(m.group(1)) if m else None


def detect_line_axis_increments(line_axes, verbose=True):
    """
    For each axis in `line_axes` that has a "volume" configured, reads that
    volume's OWN inline/crossline header spacing directly and overwrites
    the axis's "increment" with it -- so the real spacing never has to be
    manually determined or guessed. Directly reading it from the file is
    strictly more reliable than any other way of getting at it: gaps
    between annotated line NUMBERS tell you nothing about the survey's own
    native spacing (annotated lines are sparse, deliberately chosen
    positions, not adjacent ones), and assuming one survey's confirmed
    spacing applies to a different, differently-processed survey is not a
    safe inference either -- confirmed directly: two surveys in this
    project have different increments from each other.

    If a volume's actual spacing isn't uniform (multiple distinct gaps
    found), does NOT guess a single value -- leaves "increment" as
    whatever it already was and prints a warning, since silently picking
    one of several observed gaps risks reading a genuinely wrong neighbor
    with no indication anything went wrong.

    Mutates the dicts in `line_axes` in place and returns the same list,
    for convenient chaining right where line_axes is defined.
    """
    for ax in line_axes:
        volume_path = ax.get("volume")
        if not volume_path:
            continue
        segyio_axis = ax.get("segyio_axis", ax["name"])
        try:
            with segyio.open(volume_path, mode="r", iline=ax.get("iline_byte", 189),
                             xline=ax.get("xline_byte", 193)) as f:
                numbers = list(f.ilines if segyio_axis == "inline" else f.xlines)
        except Exception as e:
            if verbose:
                print(f"    increment detection [{ax['name']}]: couldn't open "
                     f"{os.path.basename(volume_path)} ({e}) -- keeping "
                     f"increment={ax.get('increment', 1)} as configured.")
            continue
        if len(numbers) < 2:
            continue
        diffs = sorted(set(b - a for a, b in zip(numbers, numbers[1:])))
        if len(diffs) != 1:
            if verbose:
                print(f"    increment detection [{ax['name']}]: {os.path.basename(volume_path)} "
                     f"has NON-UNIFORM {segyio_axis} spacing (gaps found: {diffs}) -- keeping "
                     f"increment={ax.get('increment', 1)} as configured rather than guessing "
                     f"one of these.")
            continue
        detected = int(diffs[0])
        if verbose:
            prev = ax.get("increment", 1)
            note = " (unchanged)" if prev == detected else f" (was {prev})"
            print(f"    increment detection [{ax['name']}]: {os.path.basename(volume_path)} "
                 f"{segyio_axis} spacing is {detected}{note}")
        ax["increment"] = detected
    return line_axes


def discover_survey_volumes(folder, iline_byte=189, xline_byte=193,
                            segy_ext=("*.sgy", "*.segy", "*.SGY", "*.SEGY"),
                            verbose=True):
    """
    Scan `folder` for 3D SEG-Y volumes and, for each one that actually opens
    as a regular inline/crossline grid, read its real geometry directly from
    the header: inline range, crossline range, and each axis's native
    increment. This is what lets training span an arbitrary number of
    surveys without hand-typing a path per survey -- point this at a folder
    of volumes instead of enumerating them.

    A survey's "name" is its filename stem (extension stripped), used both
    to label the axes built from it (see build_line_axes_from_volumes) and
    in any diagnostic output, so a problem always names the actual file it
    came from.

    A file that fails to open at (iline_byte, xline_byte) -- e.g. a re-
    exported subset volume without the original header assignments -- is
    reported and SKIPPED, not fatal to the scan: a folder of volumes may
    reasonably mix files at different header conventions, or contain a file
    that isn't a real 3D volume at all. Run
    L.diagnose_volume_geometry(path) directly on a skipped file to find its
    real byte locations, and pass those to this function only if every
    volume in the folder genuinely shares them -- otherwise call this
    function once per byte-location group and combine the results.

    Returns a list of dicts, one per successfully-opened volume:
      {name, path, inline_range: (lo, hi), crossline_range: (lo, hi),
       inline_increment, crossline_increment, iline_byte, xline_byte}
    Ranges and increments come directly from f.ilines / f.xlines, the same
    read detect_line_axis_increments already does per-axis -- never
    guessed, never inferred from filenames.
    """
    files = []
    for pat in segy_ext:
        files.extend(glob.glob(os.path.join(folder, pat)))
    files = sorted(set(files))

    if not files:
        if verbose:
            print(f"discover_survey_volumes: no SEG-Y files found in {folder} "
                 f"(patterns tried: {segy_ext}).")
        return []

    volumes = []
    for fp in files:
        name = os.path.splitext(os.path.basename(fp))[0]
        try:
            with segyio.open(fp, mode="r", iline=iline_byte, xline=xline_byte) as f:
                ilines = list(f.ilines)
                xlines = list(f.xlines)
        except Exception as e:
            if verbose:
                print(f"  SKIPPING {os.path.basename(fp)}: doesn't open as a regular "
                     f"inline/crossline grid at bytes {iline_byte}/{xline_byte} ({e}). "
                     f"Run L.diagnose_volume_geometry({fp!r}) to find its real byte "
                     f"locations if this file should have been included.")
            continue
        if len(ilines) < 2 or len(xlines) < 2:
            if verbose:
                print(f"  SKIPPING {os.path.basename(fp)}: fewer than 2 distinct inlines "
                     f"or crosslines found -- doesn't look like a real 3D volume.")
            continue

        def _increment(nums, axis_label):
            diffs = sorted(set(b - a for a, b in zip(nums, nums[1:])))
            if len(diffs) != 1:
                if verbose:
                    print(f"    {name}: NON-UNIFORM {axis_label} spacing (gaps: {diffs}) "
                         f"-- keeping increment=1; override manually if this matters.")
                return 1
            return int(diffs[0])

        vol = dict(
            name=name, path=fp,
            inline_range=(int(min(ilines)), int(max(ilines))),
            crossline_range=(int(min(xlines)), int(max(xlines))),
            inline_increment=_increment(ilines, "inline"),
            crossline_increment=_increment(xlines, "crossline"),
            iline_byte=iline_byte, xline_byte=xline_byte,
        )
        volumes.append(vol)
        if verbose:
            print(f"  {name}: inline {vol['inline_range']} (step {vol['inline_increment']}), "
                 f"crossline {vol['crossline_range']} (step {vol['crossline_increment']})")

    if verbose:
        print(f"discover_survey_volumes: {len(volumes)}/{len(files)} file(s) in {folder} "
             f"opened as valid 3D volumes.")
        _warn_on_overlapping_ranges(volumes)
    return volumes


def _warn_on_overlapping_ranges(volumes):
    """
    Two discovered surveys with overlapping crossline (or inline) ranges
    can't be told apart by line number alone -- parse_line_axis will refuse
    to guess and skip any file whose number falls in the overlap. Warning
    here, at discovery time, surfaces that up front instead of as a stream
    of per-file "skipping, ambiguous" messages later.
    """
    for axis_key in ("crossline_range", "inline_range"):
        for i in range(len(volumes)):
            for j in range(i + 1, len(volumes)):
                a, b = volumes[i][axis_key], volumes[j][axis_key]
                lo, hi = max(a[0], b[0]), min(a[1], b[1])
                if lo <= hi:
                    print(f"    NOTE: {volumes[i]['name']} and {volumes[j]['name']} have "
                         f"OVERLAPPING {axis_key} {lo}..{hi}. A 2D line numbered in that "
                         f"overlap is assigned by its FILENAME: it must contain the volume's "
                         f"name (e.g. '{volumes[i]['name']}_XLine_{lo}.sgy'). A line in the "
                         f"overlap whose filename names neither survey is skipped for 2.5D "
                         f"(see parse_line_axis).")


def build_line_axes_from_volumes(volumes, verbose=True):
    """
    Turn discovered survey volumes (see discover_survey_volumes) into a
    line_axes list: two entries per survey (crossline-indexed and inline-
    indexed lines), each carrying that survey's own volume path, byte
    locations, increment and line_range -- ready to pass straight to CFG.

    Every entry uses the SAME generic filename pattern (just "the axis word
    plus a number"), so no survey-specific regex has to be written by hand.
    Each entry also carries "survey" -- the volume's filename stem -- which
    parse_line_axis uses to resolve a 2D line whose number falls inside
    more than one survey's range: if the line's filename contains a
    survey's name (e.g. "SurveyA_XLine_2200.sgy" with volume
    "SurveyA.sgy"), that survey wins. Line-number range is the fallback
    when the filename names no survey. See parse_line_axis for the full
    resolution order.
    """
    axes = []
    for v in volumes:
        axes.append(dict(
            name=f"XLine_{v['name']}", regex=r"(?i)(?:x-?line|crossline)[_\s]*(\d+)",
            volume=v["path"], segyio_axis="crossline", survey=v["name"],
            iline_byte=v["iline_byte"], xline_byte=v["xline_byte"],
            increment=v["crossline_increment"], line_range=v["crossline_range"],
        ))
        axes.append(dict(
            name=f"InLine_{v['name']}", regex=r"(?i)in-?line[_\s]*(\d+)",
            volume=v["path"], segyio_axis="inline", survey=v["name"],
            iline_byte=v["iline_byte"], xline_byte=v["xline_byte"],
            increment=v["inline_increment"], line_range=v["inline_range"],
        ))
    if verbose:
        print(f"build_line_axes_from_volumes: {len(axes)} axis entries from "
             f"{len(volumes)} survey volume(s).")
    return axes


def auto_line_axes(volumes_folder, iline_byte=189, xline_byte=193,
                   segy_ext=("*.sgy", "*.segy", "*.SGY", "*.SEGY"), verbose=True):
    """
    Convenience wrapper: discover every 3D volume in `volumes_folder` and
    build a ready-to-use line_axes list from them in one call --

        line_axes = L.auto_line_axes(os.path.join(ROOT, "3D_Seismic"))

    covers training spanning any number of surveys with no manual per-
    survey path or filename-prefix regex to maintain: add or remove a
    volume from the folder and the next run picks it up.

    Equivalent to build_line_axes_from_volumes(discover_survey_volumes(...))
    -- call those two separately instead if you need to inspect or filter
    the discovered volumes (e.g. drop one) before building axes from them.

    Raises if the folder contains no valid volumes -- an empty line_axes
    silently disables 2.5D context everywhere, which is a worse failure
    than stopping here with a clear reason.
    """
    volumes = discover_survey_volumes(volumes_folder, iline_byte, xline_byte, segy_ext, verbose)
    if not volumes:
        raise RuntimeError(
            f"No valid 3D SEG-Y volumes found in {volumes_folder}. 2.5D context needs at "
            f"least one. Check the folder path, or run "
            f"L.diagnose_volume_geometry(path) on a specific file in it if you expected "
            f"volumes there to be found.")
    return build_line_axes_from_volumes(volumes, verbose)


def parse_line_axis(path, line_axes):
    """
    Try each axis definition in `line_axes` (a list of dicts, each with
    "name", "regex", "increment", and optionally "line_range") against a
    filename, and return (axis_name, number, increment) for the resolved
    match, or (None, None, None).

    This exists because a survey can have more than one kind of 2D line --
    e.g. crossline-indexed and inline-indexed files mixed in the same
    folders, on different numbering and different spacing. A file only ever
    belongs to ONE axis; its neighbors must come from the SAME axis (an
    inline's neighbors are other inlines, never crosslines -- they're
    perpendicular directions in the survey, not interchangeable).

    With MULTIPLE surveys sharing a generic axis regex (see
    auto_line_axes/discover_survey_volumes) -- where a filename alone can't
    say which survey a line belongs to -- entries may carry a "line_range"
    (lo, hi): the real min/max line number that survey's volume actually
    has on this axis, read directly from its header. When more than one
    regex matches the same file, ties are broken by which entry's
    line_range actually contains the parsed number, since a line's number
    genuinely can't belong to a survey whose volume doesn't have it.

    Resolution order:
      1. Only one regex matches -> use it (unconditionally; no ambiguity).
      2. Several match, and the FILENAME names exactly one of their surveys
         (entries carry "survey" = the volume's filename stem; see
         build_line_axes_from_volumes) -> use that survey. This is the
         common, reliable case: a 2D line exported from a volume usually
         keeps the volume's name as its prefix. If the number is outside
         that survey's real range, the file is skipped with a warning
         instead -- the name and the geometry disagree, so something is
         wrong with the file or its name.
      3. Several match, no survey named in the filename: exactly one has
         the number inside its line_range -> use that one (geometry
         disambiguates).
      4. Several match, none have a line_range at all (the plain
         single/manual-multi-survey style, prefix-disambiguated by regex
         instead) -> first match wins, exactly as before.
      5. Anything else -- genuinely ambiguous. Refuses to guess: warns
         naming the file and every tied candidate, returns no match. A
         silently wrong survey assignment is a worse failure than a line
         that doesn't get indexed -- the latter is visible immediately
         (that line just gets no 2.5D neighbors), the former looks like a
         real result.
    """
    base = os.path.basename(path)
    matches = []
    for ax in line_axes:
        m = re.search(ax["regex"], base)
        if m:
            matches.append((ax, int(m.group(1))))

    if not matches:
        return None, None, None
    if len(matches) == 1:
        ax, num = matches[0]
        return ax["name"], num, int(ax.get("increment", 1))

    # Survey named in the filename. Compared case-insensitively; if one
    # survey name is a substring of another (e.g. "Survey" and "Survey_B"),
    # the LONGEST match is the specific one.
    base_l = base.lower()
    named = [(ax, num) for ax, num in matches
             if ax.get("survey") and ax["survey"].lower() in base_l]
    if named:
        longest = max(len(ax["survey"]) for ax, _ in named)
        named = [(ax, num) for ax, num in named if len(ax["survey"]) == longest]
    if len(named) == 1:
        ax, num = named[0]
        rng = ax.get("line_range")
        if rng and not (rng[0] <= num <= rng[1]):
            print(f"    parse_line_axis: {base} names survey {ax['survey']!r}, but line "
                 f"{num} is outside that survey's real range {rng}. Skipping this file -- "
                 f"either the filename or the line number is wrong, and reading neighbors "
                 f"from either survey would be a guess.")
            return None, None, None
        return ax["name"], num, int(ax.get("increment", 1))

    ranged_hits = [(ax, num) for ax, num in matches
                  if ax.get("line_range") and ax["line_range"][0] <= num <= ax["line_range"][1]]
    rangeless = [(ax, num) for ax, num in matches if not ax.get("line_range")]

    if len(ranged_hits) == 1 and not rangeless:
        ax, num = ranged_hits[0]
        return ax["name"], num, int(ax.get("increment", 1))
    if not ranged_hits and rangeless:
        ax, num = rangeless[0]   # first-match-wins, unchanged legacy behavior
        return ax["name"], num, int(ax.get("increment", 1))
    if not ranged_hits and not rangeless:
        candidates = ", ".join(f"{ax['name']} (has {ax.get('line_range')})" for ax, _ in matches)
        print(f"    parse_line_axis: {base} matches {len(matches)} survey/axis entries "
             f"by filename, but its line number isn't inside ANY of their real ranges -- "
             f"{candidates}. Likely a naming/regex collision rather than a real neighbor of "
             f"either survey. Skipping this file.")
        return None, None, None

    candidates = ", ".join(f"{ax['name']} (range {ax.get('line_range')})" for ax, _ in matches)
    print(f"    parse_line_axis: {base} matches {len(matches)} survey/axis entries "
         f"and cannot be resolved unambiguously -- {candidates}. Skipping this file "
         f"rather than guessing which survey it belongs to; a wrong guess here would "
         f"read 2.5D neighbors from the wrong volume with no visible symptom.")
    return None, None, None


def build_line_index(folders, line_axes, segy_ext, verbose=True):
    """
    Scan `folders` for SEG-Y files matching any axis in `line_axes`, and
    build a {(axis_name, number): filepath} lookup used to find 2.5D context
    neighbors. Keying on (axis_name, number) rather than just number is what
    keeps a crossline and an inline that happen to share a number from
    colliding. Later folders don't overwrite earlier matches, so list your
    highest-priority folder (e.g. TrainingSeismic) first.

    For each axis, cross-checks its configured increment against the actual
    minimum gap seen between that axis's numbers, and warns on a mismatch --
    catching a wrong increment here is much easier to diagnose than
    discovering it later as every neighbor silently falling back to
    "not found".
    """
    index = {}
    by_axis = {ax["name"]: [] for ax in line_axes}
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        files = []
        for pat in segy_ext:
            files.extend(glob.glob(os.path.join(folder, pat)))
        for fp in sorted(set(files)):
            axis_name, n, _ = parse_line_axis(fp, line_axes)
            if axis_name is None:
                continue
            key = (axis_name, n)
            if key not in index:
                index[key] = fp
                by_axis[axis_name].append(n)

    if verbose:
        for ax in line_axes:
            nums = sorted(by_axis[ax["name"]])
            if not nums:
                print(f"Line index [{ax['name']}]: NO files matched '{ax['regex']}' "
                      f"in {folders}.")
                continue
            lo, hi = nums[0], nums[-1]
            print(f"Line index [{ax['name']}]: {len(nums)} file(s) matched "
                  f"'{ax['regex']}', numbers {lo}..{hi}")
            if len(nums) >= 2:
                gaps = sorted(set(b - a for a, b in zip(nums, nums[1:])))
                min_gap = gaps[0]
                expected = int(ax.get("increment", 1))
                if min_gap != expected:
                    print(f"    WARNING: '{ax['name']}' increment is set to {expected}, "
                          f"but the smallest gap actually seen is {min_gap} (all gaps: "
                          f"{gaps[:6]}{'...' if len(gaps) > 6 else ''}). If {min_gap} is "
                          f"the real spacing, update this axis's increment -- otherwise "
                          f"2.5D context will silently fall back to 'not found' for "
                          f"every neighbor on this axis.")
    return index


def _repeat_center_stack(line, cfg):
    """
    Degrade to (2*context_radius+1, H, W) with every channel equal to the
    center line's own amplitude. Used whenever real neighbors can't be
    resolved at all (no line index, unparseable filename, unknown axis). This
    keeps the channel count correct for the trained model -- the alternative,
    returning None, is what causes a shape-mismatch crash three layers deep
    inside the model instead of a clear warning here.
    """
    radius = int(cfg.context_radius)
    return np.repeat(line.seismic[None, ...], 2 * radius + 1, axis=0)


def _find_neighbor_array(axis_name, num, line_index, axis_def, verbose=True):
    """
    Locate the RAW (unnormalized, full-height) seismic array for one 2.5D
    neighbor: try a pre-exported file first (line_index), then fall back to
    reading it live from a 3D volume if this axis has one configured
    (axis_def["volume"]). Returns None if neither source has it.

    Keeping this source-agnostic means the caller's shape/height validation
    is identical either way -- a volume-sourced neighbor is checked exactly
    as strictly as a file-sourced one.
    """
    p = line_index.get((axis_name, num))
    if p is not None:
        return load_oriented_seismic(p)

    volume_path = (axis_def or {}).get("volume")
    if not volume_path:
        return None
    try:
        return read_volume_line_cached(
            volume_path, axis_def.get("segyio_axis", axis_name), num,
            iline_byte=axis_def.get("iline_byte", 189),
            xline_byte=axis_def.get("xline_byte", 193))
    except Exception as e:
        if verbose:
            print(f"    2.5D [{axis_name}] line {num}: volume read failed ({e})")
        return None


def same_volume_file(a, b):
    """
    True if two paths name the same SEG-Y volume. Compares normalized
    absolute paths first; failing that, the file NAME alone (case-
    insensitive). The name fallback matters because a checkpoint records
    the volume paths from the machine and folder it was trained in, and the
    same survey file is routinely referenced later through a different
    folder, drive letter or slash style. Two different surveys sharing one
    file name is far less likely than one survey reached by two paths.
    """
    if not a or not b:
        return False
    na = os.path.normcase(os.path.abspath(a))
    nb = os.path.normcase(os.path.abspath(b))
    if na == nb:
        return True
    return os.path.basename(na) == os.path.basename(nb)


def build_context_stack(line, center_path, line_index, cfg, verbose=True, axis_num_override=None):
    """
    Build the 2.5D input stack: (2*context_radius+1, H, W), with the center
    line's own normalized amplitude at the middle channel and its neighbors
    at the others.

    The center file's axis (crossline, inline, ...) and number are either
    given directly via axis_num_override=(axis_name, number) -- used by
    build_line_from_volume(), which already knows these precisely -- or, if
    not given, detected from center_path's filename via cfg.line_axes (see
    parse_line_axis). Neighbors are looked up ONLY within that same axis:
    center_num + offset * that axis's increment, for offset in
    -radius..+radius. Mixing axes for neighbors would be physically
    meaningless (an inline's neighbors must be other inlines, not crosslines).

    Each neighbor is sourced from a pre-exported file if one is indexed for
    it, otherwise (if this axis has a "volume" entry in cfg.line_axes) read
    LIVE from that 3D SEG-Y volume -- no export needed. See
    load_line_from_volume() for what that requires of the volume's headers.
    An axis's "volume" entry uses segyio's own "inline"/"crossline"
    terminology internally (axis_def["segyio_axis"], default = the axis's own
    "name"), independent of what you happen to call the axis in CFG.

    Neighbors are anchored to the CENTER line's exact row range (row_offset,
    height) rather than re-intersecting horizons -- this guarantees every
    channel represents the same physical depth at the same row index, which
    is the only thing that makes stacking them meaningful. Neighbors are
    normalized with the CENTER line's stats (not recomputed per-neighbor), so
    amplitude means the same thing in every channel.

    A missing or unusable neighbor falls back to the nearest already-resolved
    channel (which is the center line itself, at first). If every neighbor is
    missing, the stack is still returned but a warning fires -- at that point
    2.5D is doing nothing beyond wasting channels, since every extra channel
    is just a copy of the center line.
    """
    if line_index is None:
        if verbose:
            print("    2.5D requested but no line_index was built -- "
                  "using the center channel repeated (no real context).")
        line.context_found = 0
        return _repeat_center_stack(line, cfg)

    if axis_num_override is not None:
        axis_name, center_num = axis_num_override
        # axis_name here is segyio's generic "inline"/"crossline" (from
        # build_line_from_volume, which doesn't know or care about
        # per-survey axis names) -- NOT one of cfg.line_axes' own "name"
        # values, which are survey-specific (e.g. "XLine_SurveyA",
        # "XLine_SurveyB") precisely so a line's neighbors never accidentally
        # come from the wrong survey. Matching by name here would (and
        # did) silently fail to find ANY axis, since none of them are
        # literally named "crossline". Resolve unambiguously instead by
        # segyio_axis (which axis direction) together with which volume is
        # ACTUALLY being predicted from right now (cfg.predict_volume_path)
        # -- there's exactly one line_axes entry matching both, regardless
        # of how many surveys are configured.
        predict_vol = getattr(cfg, "predict_volume_path", None)
        axis_def = next((ax for ax in cfg.line_axes
                        if ax.get("segyio_axis", ax["name"]) == axis_name
                        and predict_vol and same_volume_file(ax.get("volume"), predict_vol)),
                        None)
        if axis_def is None:
            # No predict_volume_path set, or nothing matched it. Try
            # segyio_axis alone -- but ONLY if that's unambiguous (exactly
            # one candidate); with two+ surveys sharing the same
            # segyio_axis, picking "the first one found" would silently
            # guess which survey, exactly the failure mode this whole fix
            # exists to prevent.
            candidates = [ax for ax in cfg.line_axes
                         if ax.get("segyio_axis", ax["name"]) == axis_name]
            if len(candidates) == 1:
                axis_def = candidates[0]
            else:
                # last resort: exact name match, for any setup where an
                # axis really is just named "inline"/"crossline" directly
                axis_def = next((ax for ax in cfg.line_axes if ax["name"] == axis_name), {})
        step = int(axis_def.get("increment", 1))
        axis_name = axis_def.get("name", axis_name)
    else:
        axis_name, center_num, step = parse_line_axis(center_path, cfg.line_axes)
        if axis_name is None:
            if verbose:
                axis_list = ", ".join(f"{ax['name']}='{ax['regex']}'" for ax in cfg.line_axes)
                print(f"    2.5D: {os.path.basename(center_path)} didn't match any configured "
                      f"axis ({axis_list}) -- using the center channel repeated (no real "
                      f"context). If this is a genuinely new kind of line, add an entry "
                      f"for it to cfg.line_axes.")
            line.context_found = 0
            return _repeat_center_stack(line, cfg)
        axis_def = next((ax for ax in cfg.line_axes if ax["name"] == axis_name), {})
    radius = int(cfg.context_radius)
    H, W = line.shape
    r0 = line.row_offset

    chans, found = [], 0
    last_valid = line.seismic
    for off in range(-radius, radius + 1):
        if off == 0:
            chans.append(line.seismic)
            last_valid = line.seismic
            continue

        num = center_num + off * step
        raw = _find_neighbor_array(axis_name, num, line_index, axis_def, verbose)
        if raw is None:
            if verbose:
                src_note = " (checked file index and volume)" if axis_def.get("volume") \
                    else " (no volume configured for this axis)"
                print(f"    2.5D [{axis_name}] offset {off:+d} (line {num}): not found"
                      f"{src_note} -- reusing nearest available channel")
            chans.append(last_valid)
            continue
        if raw.shape[1] != W:
            if verbose:
                print(f"    2.5D [{axis_name}] offset {off:+d} (line {num}): "
                      f"{raw.shape[1]} traces, expected {W} -- skipping, reusing "
                      f"nearest available channel")
            chans.append(last_valid)
            continue
        if r0 + H > raw.shape[0]:
            if verbose:
                print(f"    2.5D [{axis_name}] offset {off:+d} (line {num}): too short "
                      f"vertically for this crop window -- skipping, reusing nearest "
                      f"available channel")
            chans.append(last_valid)
            continue

        sl_n = apply_normalization(raw[r0:r0 + H, :], line.center, line.scale, line.clip_limit)
        chans.append(sl_n)
        last_valid = sl_n
        found += 1

    if verbose:
        print(f"    2.5D context: {found}/{2 * radius} real neighbor line(s) found "
              f"(axis={axis_name}, radius={radius}, center line {center_num})")
        if found == 0:
            print("    WARNING: every neighbor is missing -- all extra channels are "
                  "just copies of the center line. Check that this axis has a 3D "
                  "volume configured in line_axes (or, if using pre-exported "
                  "neighbor files, that line_index actually found them).")

    line.context_found = found
    return np.stack(chans, axis=0).astype(np.float32)


def find_no_data_bottom(seismic_full, r0, energy_threshold_ratio=0.05, smooth_sigma=5.0, margin=0):
    """
    Detect where real seismic signal actually stops (from the bottom) within
    seismic_full[r0:, :], using row-wise amplitude variance -- the same
    style of detector used to auto-crop quiet zones, applied here to the
    bottom of the window.

    A genuine no-data tail (zero-padding or a flat fill beyond the file's
    real recorded/migrated extent) has near-zero row-to-row amplitude
    variance -- exactly what this flags. A horizon pick can't do this job:
    it has no opinion about where the FILE's actual data ends, only about
    geology, so extending a crop window to n_samples_full happily includes
    any no-data tail sitting past the real signal.

    Returns a row index in FULL-section coordinates: the last row with real
    signal, plus `margin` rows of context, clipped to seismic_full.shape[0].
    Falls back to seismic_full.shape[0] (no trim) if no active region is
    detected at all -- better to keep the whole thing than guess wrong.
    """
    sub = seismic_full[r0:, :]
    if sub.shape[0] == 0:
        return seismic_full.shape[0]
    row_std = np.std(sub, axis=1)
    smoothed = ndi.gaussian_filter1d(row_std, sigma=smooth_sigma)
    threshold = np.max(smoothed) * energy_threshold_ratio
    active = np.where(smoothed > threshold)[0]
    if active.size == 0:
        return seismic_full.shape[0]
    last_active = r0 + int(active[-1]) + 1
    return min(seismic_full.shape[0], last_active + margin)


def _crop_window(seismic_full, cfg, verbose=True):
    """
    Horizon-free replacement for the old _crop_and_zone(). There are no
    horizons on this survey, so there are no zones and no geometric ROI.

    This is now a PASSTHROUGH -- the array is never physically resized.
    An earlier version optionally trimmed dead rows/columns off the edges
    (auto_crop_dead_zones), but that was removed: cropping changes the
    array's actual shape, and a saved napari annotation file expects to
    line up with the array it was painted against -- if the line gets
    cropped differently on a later run (a different amount of detected
    dead space, or the setting toggled), the saved annotation can end up
    misaligned with the newly-built line, which surfaced as annotations
    appearing to silently disappear. mask_no_data_zones (detect_no_data_mask)
    covers the same need -- excluding no-data from normalization, training,
    and prediction output -- without ever touching any array's shape, so
    that whole class of bug can't happen.

    Returns dict(seismic=seismic_full, r0=0, n_samples_full=..., c0=0,
    n_traces_full=...) -- r0/c0 are always 0 now, kept as fields (rather
    than removed) because row_offset/col_offset/n_samples_full/
    n_traces_full are still used elsewhere (SEG-Y header positioning on
    export), and other code reads them unconditionally.
    """
    n_full = seismic_full.shape[0]
    w_full = seismic_full.shape[1]
    if verbose:
        print(f"    window shape {seismic_full.shape} (no cropping -- full line kept)")
    return dict(seismic=seismic_full, r0=0, n_samples_full=n_full, c0=0, n_traces_full=w_full)


def detect_no_data_mask(seismic, threshold_ratio=0.02, margin=3, max_no_data_fraction=0.6,
                        verbose=False, top_mode="rows", top_threshold=0.10, top_window=3,
                        top_margin=1, top_median=5):
    """
    Detects no-data as STRAIGHT ROWS/COLUMNS at the edges only -- using
    row-wise / column-wise AGGREGATE variance, not per-pixel local
    variance. Deliberately simple: this project went through several
    rounds of increasingly sophisticated per-pixel detection trying to
    also catch a diagonal no-data wedge (isotropic-spot filtering,
    border-touching, bridge-breaking via morphological opening, edge-
    anchored per-pixel runs), and each added layer of sophistication came
    with its own new failure mode -- the last one (a smoothing window
    blending real data into the detected edge, leaking into real, PAINTED
    data next to genuine padding) was found on real data after four
    earlier ones. Row/column AGGREGATE variance has no equivalent
    "blending window straddling a boundary" failure mode, because a row
    either IS quiet as a whole or it ISN'T -- there's no per-pixel
    smoothing kernel that can straddle a true edge. The tradeoff, by
    design: this can only detect a straight-edged no-data band, not a
    diagonal wedge (e.g. from a rotated-rectangle survey extracted into
    an axis-aligned bounding box) -- accepted deliberately in exchange for
    being far simpler to reason about and far less prone to new edge
    cases.

    For each of the four edges (top, bottom, left, right): computes that
    row's/column's own aggregate std; a row/column counts as no-data if
    it's quiet AND part of an unbroken run starting exactly at that edge
    (stops at the first non-quiet row/column, same reasoning as before --
    never "jumps across" a real-signal gap to reach something beyond it).

    Dead traces (constant from top to bottom) and the `margin` traces next to
    them are always masked and left out of the max_no_data_fraction check
    below.

    max_no_data_fraction: if the final result still covers more than this
    fraction of the line's live traces, that's implausible for genuine padding on real
    survey data and far more likely a failed detection -- masking is
    disabled ENTIRELY for this line rather than risk hiding a large block
    of real (possibly painted) data, and this prints a warning so it's
    visible rather than silent.

    Returns a boolean (H, W) mask, True = no-data.
    """
    seismic = seismic.astype(np.float64)
    H, W = seismic.shape

    row_std = np.std(seismic, axis=1)
    col_std = np.std(seismic, axis=0)
    row_peak = float(np.percentile(row_std, 99.0))
    col_peak = float(np.percentile(col_std, 99.0))
    row_quiet = (row_std < row_peak * threshold_ratio) if row_peak > 0 else np.zeros(H, dtype=bool)
    col_quiet = (col_std < col_peak * threshold_ratio) if col_peak > 0 else np.zeros(W, dtype=bool)

    mask = np.zeros((H, W), dtype=bool)

    # top edge: contiguous quiet rows starting at row 0
    top_run = 0
    for r in range(H):
        if row_quiet[r]:
            top_run += 1
        else:
            break
    if top_run > 0:
        mask[:min(top_run + margin, H), :] = True

    # Top, trace by trace (top_mode="trace"): walk down each trace from the
    # first sample until its local energy first rises -- the water column
    # above a dipping seafloor, which whole quiet rows can't reach below the
    # seafloor's shallowest point. Only ever from the top: from the sides a
    # dim body could look like no-data.
    top_trace_median = 0
    if top_mode == "trace":
        onset = top_trace_onset(seismic, top_threshold, top_window, top_margin, top_median)
        mask |= np.arange(H)[:, None] < onset[None, :]
        top_trace_median = int(np.median(onset))
    elif top_mode != "rows":
        raise ValueError(f"top_mode must be 'rows' or 'trace', got {top_mode!r}")

    # bottom edge
    bottom_run = 0
    for r in range(H - 1, -1, -1):
        if row_quiet[r]:
            bottom_run += 1
        else:
            break
    if bottom_run > 0:
        mask[max(0, H - bottom_run - margin):, :] = True

    # left edge: contiguous quiet columns starting at column 0
    left_run = 0
    for c in range(W):
        if col_quiet[c]:
            left_run += 1
        else:
            break
    if left_run > 0:
        mask[:, :min(left_run + margin, W)] = True

    # right edge
    right_run = 0
    for c in range(W - 1, -1, -1):
        if col_quiet[c]:
            right_run += 1
        else:
            break
    if right_run > 0:
        mask[:, max(0, W - right_run - margin):] = True

    # Dead traces (constant from top to bottom: all-zero in the raw volume, a
    # single constant once normalized) are no-data with certainty, wherever
    # they are, so they are always masked and don't count towards the
    # max_no_data_fraction check, which judges the detection on the LIVE
    # traces only. Without this, a section running mostly through a survey's
    # dead corner (multi-direction prediction) tripped the check and lost
    # masking entirely, and its water column was labelled (2026-12-08).
    # The `margin` traces next to a dead trace are just as certain (the safety
    # band every edge run gets): a section clipping a dead corner's tip with
    # only those few live traces would otherwise be 100% "flagged" and trip
    # the check too (2026-12-09).
    dead = np.ptp(seismic, axis=0) == 0
    certain = dead.copy()
    for d in range(1, margin + 1):
        certain[d:] |= dead[:-d]
        certain[:-d] |= dead[d:]
    mask[:, certain] = True
    judged = ~certain
    frac = float(mask[:, judged].mean()) if judged.any() else 0.0
    if frac > max_no_data_fraction:
        print(f"  WARNING: no-data detection flagged {frac:.1%} of this line's live traces -- "
             f"implausible for genuine padding on real survey data, and far more likely a failed "
             f"detection than actual no-data this extensive. Disabling no-data masking "
             f"for this line's live traces (dead traces and the {margin} next to them stay "
             f"masked) rather than risk hiding real (possibly painted) data. Check this line's "
             f"amplitude directly if genuine no-data really is this extensive, or lower "
             f"threshold_ratio and retry.")
        out = np.zeros((H, W), dtype=bool)
        out[:, certain] = True
        return out
    if verbose:
        print(f"    no-data mask: {frac:.1%} of the window flagged "
             f"(top={top_run}, bottom={bottom_run}, left={left_run}, right={right_run} rows/cols"
             + (f"; top per trace: median {top_trace_median} samples" if top_mode == "trace" else "")
             + ")")
    return mask


def top_trace_onset(seismic, threshold=0.10, window=3, margin=1, median=5):
    """
    Per trace, the first sample where data starts, scanning from the top:
    the first sample whose local RMS energy (over `window` samples) exceeds
    `threshold` x the section's 99th percentile of |amplitude|, minus
    `margin` samples kept above it as data, then median-filtered over
    `median` neighbouring traces against single-trace spikes. A trace with
    no energy anywhere gets H (all no-data). Scale-invariant (the threshold
    is relative), so raw and normalized sections give the same result.
    """
    from scipy.ndimage import uniform_filter1d, median_filter
    s = np.asarray(seismic, dtype=np.float64)
    H = s.shape[0]
    ref = float(np.percentile(np.abs(s), 99.0))
    if ref <= 0:
        return np.zeros(s.shape[1], dtype=int)
    rms = np.sqrt(uniform_filter1d(s ** 2, window, axis=0).clip(0))
    above = rms > threshold * ref
    onset = np.where(above.any(0), above.argmax(0), H)
    if median > 1:
        onset = median_filter(onset, size=median, mode="nearest")
    return np.maximum(onset - margin, 0).astype(int)


def no_data_kwargs(cfg):
    """detect_no_data_mask() arguments from a CFG (or checkpoint snapshot),
    so training, normalization statistics and prediction all mask alike."""
    return dict(threshold_ratio=getattr(cfg, "no_data_threshold_ratio", 0.02),
                max_no_data_fraction=getattr(cfg, "max_no_data_fraction", 0.6),
                margin=getattr(cfg, "no_data_margin", 3),
                top_mode=getattr(cfg, "no_data_top", "rows"),
                top_threshold=getattr(cfg, "no_data_top_threshold", 0.10),
                top_window=getattr(cfg, "no_data_top_window", 3),
                top_margin=getattr(cfg, "no_data_top_margin", 1),
                top_median=getattr(cfg, "no_data_top_median", 5))


def apply_no_data_mask_override(line, threshold_ratio=0.02, margin=3, max_no_data_fraction=0.6,
                                **top_kwargs):
    """
    Recompute detect_no_data_mask() directly on `line.seismic` and OR it
    into line.no_data_mask -- for turning on no-data OUTPUT masking at
    PREDICTION time on a line built under a checkpoint's own cfg_snapshot
    that had mask_no_data_zones off (or predates the setting entirely).

    Safe to apply independent of what the checkpoint was actually trained
    with: this only changes what survives into the OUTPUT (predict_line's
    mask_to_roi masking, and any export reading line.roi_mask) -- it does
    NOT retroactively change normalization, which already happened when the
    model was trained and must stay exactly what the model saw, not what
    you wish in hindsight it had seen. Forcing a genuinely no-data pixel to
    -1 in the export is correct regardless of whether the model's own
    training normalization excluded no-data pixels or not; the model's
    prediction there was never meaningful either way.

    ORs into any existing mask rather than replacing it, so this only ever
    adds exclusions, never removes ones the checkpoint's own snapshot (if
    mask_no_data_zones was on at training time) already correctly made.

    Modifies `line` in place and returns it, for convenient chaining.
    """
    fresh = detect_no_data_mask(line.seismic, threshold_ratio=threshold_ratio,
                                max_no_data_fraction=max_no_data_fraction, margin=margin,
                                **top_kwargs)
    line.no_data_mask = fresh if line.no_data_mask is None else (line.no_data_mask | fresh)
    return line


def _build_line_common(name, path_field, seismic_full, trace_xy, z_start, dz, n_samples,
                       cfg, verbose=True, norm_stats=None, axis_num_override=None,
                       line_index=None):
    """
    Everything after the raw (seismic, coordinates) load: crop,
    normalization, SeismicLine assembly, and 2.5D context attachment.
    Shared by prepare_line() (file source) and build_line_from_volume()
    (volume source) so those two only differ in how they obtain raw data.

    norm_stats=(center, scale, clip_limit), if given, is applied directly
    instead of computed from this line -- see compute_volume_norm_stats for
    why that matters when predicting many lines from one volume.
    """
    z = _crop_window(seismic_full, cfg, verbose)
    if z is None:
        return None

    # No horizons -> no geological ROI restriction; the only thing that can
    # still exclude a pixel is detected no-data (see detect_no_data_mask).
    # Off by default -- computed here (not after normalization) so a large
    # no-data region doesn't skew normalization statistics, in addition to
    # being masked in the final prediction output.
    no_data_mask = None
    roi = np.ones(z["seismic"].shape, dtype=bool)
    if getattr(cfg, "mask_no_data_zones", False):
        no_data_mask = detect_no_data_mask(z["seismic"], verbose=verbose, **no_data_kwargs(cfg))
        roi = ~no_data_mask
        if verbose:
            pct = 100.0 * no_data_mask.mean()
            print(f"    no-data mask: {pct:.1f}% of the window flagged (excluded from "
                 f"normalization, training, and prediction)")

    if norm_stats is not None:
        center, scale, clip_limit = norm_stats
        seismic_n = apply_normalization(z["seismic"], center, scale, clip_limit)
    else:
        seismic_n, center, scale, clip_limit = normalize_for_line(
            z["seismic"], roi, cfg.clip_percentile)

    c0 = z["c0"]
    trace_xy_cropped = trace_xy[c0:c0 + z["seismic"].shape[1]] if trace_xy is not None else None

    line = SeismicLine(name=name, path=path_field, seismic=seismic_n,
                       row_offset=z["r0"], n_samples_full=z["n_samples_full"],
                       center=center, scale=scale,
                       sample_interval=abs(dz), trace_spacing=mean_trace_spacing(trace_xy_cropped),
                       clip_limit=clip_limit, trace_xy=trace_xy_cropped, z_start=z_start,
                       col_offset=c0, n_traces_full=z["n_traces_full"],
                       no_data_mask=no_data_mask)

    if getattr(cfg, "use_25d", False):
        line.context = build_context_stack(line, path_field, line_index, cfg, verbose,
                                           axis_num_override=axis_num_override)
    return line


def prepare_line(segy_path, cfg, verbose=True, line_index=None, norm_stats=None):
    """Build a SeismicLine from a standalone 2D SEG-Y file. norm_stats=
    (center, scale, clip_limit) applies those statistics instead of the
    line's own (see volume_norm_stats)."""
    name = os.path.splitext(os.path.basename(segy_path))[0]
    if verbose:
        print(f"  {name}")
    seismic_full = load_oriented_seismic(segy_path)
    trace_xy = extract_trace_coordinates(segy_path)
    z_start, dz, n_samples = get_segy_z_info(segy_path)
    return _build_line_common(name, segy_path, seismic_full, trace_xy, z_start, dz,
                              n_samples, cfg, verbose, norm_stats=norm_stats,
                              line_index=line_index)


def build_line_from_volume(f, axis, number, cfg, verbose=True, norm_stats=None,
                           line_index=None):
    """
    Build a SeismicLine straight out of an open 3D volume handle, without
    any per-line SEG-Y export. `f` is an open segyio handle from
    open_volume(); axis is "inline" or "crossline".
    """
    got = _read_line_from_open_volume(f, axis, number)
    if got is None:
        if verbose:
            print(f"  {axis} {number}: not in this volume -- skipping.")
        return None
    seismic_full, trace_xy, z_start, dz, n_samples, varying_axis_numbers = got
    name = f"{axis}_{number}"
    if verbose:
        print(f"  {name}  (from volume, {axis} {number})")
    line = _build_line_common(name, f"<volume>:{axis}:{number}", seismic_full, trace_xy,
                              z_start, dz, n_samples, cfg, verbose, norm_stats=norm_stats,
                              axis_num_override=(axis, number), line_index=line_index)
    if line is not None:
        # varying_axis_numbers must stay aligned with line.seismic's actual
        # column count. col_offset is always 0 now (no cropping happens
        # anymore), so this slice is a no-op in practice -- kept for
        # safety, since line.seismic's width is still the authority here,
        # not an assumption that it always equals len(varying_axis_numbers).
        c0 = line.col_offset
        line.varying_axis_numbers = varying_axis_numbers[c0:c0 + line.seismic.shape[1]]
    return line


def _detect_axis_increment(volume_path, axis, iline_byte=189, xline_byte=193):
    """Native line step of one axis, read from the volume's own header, or None."""
    try:
        with segyio.open(volume_path, mode="r", iline=iline_byte, xline=xline_byte) as f:
            nums = np.asarray(f.ilines if axis == "inline" else f.xlines)
    except Exception:
        return None
    d = np.unique(np.diff(np.sort(nums)))
    d = d[d > 0]
    return int(d.min()) if len(d) else None


def ensure_context_volume(cfg, axis, volume_path, increment=None, verbose=True):
    """
    Make 2.5D context read its neighbours from the volume being predicted,
    along `axis` ("inline" / "crossline"), before predicting lines straight
    out of that volume. Call this once, before the per-line loop, in EVERY
    volume-based prediction path (per-line and probability cube alike).

    What it does:
      * Records volume_path as cfg.predict_volume_path, which is how
        build_context_stack picks the right axis entry when several surveys
        share the same axis direction.
      * If cfg.line_axes already has an entry for this axis direction AND
        this volume (same file -- see same_volume_file, which tolerates the
        checkpoint having been trained from a different folder), that entry
        is used, pointed at volume_path as given here, and keeps its own
        increment (read from the header at training time).
      * Otherwise -- a survey the model never saw in training, or an older
        checkpoint -- a new entry is created for this volume, with the
        increment read from the volume's own header.
      * increment, if given, overrides whatever the entry has. Leave it None
        unless you know the header is wrong: surveys differ (1 vs 2 in this
        project's own two surveys), and a wrong step silently reads the
        wrong neighbour lines.

    Returns (new_cfg, patched). new_cfg is a shallow copy with a new
    line_axes list; the original cfg is never mutated.
    """
    ib = getattr(cfg, "iline_byte", 189)
    xb = getattr(cfg, "xline_byte", 193)
    new_axes, patched, match = [], False, None
    for ax in cfg.line_axes:
        ax = dict(ax)
        if (match is None and ax.get("segyio_axis", ax["name"]) == axis
                and same_volume_file(ax.get("volume"), volume_path)):
            match = ax
            if ax.get("volume") != volume_path:
                ax["volume"] = volume_path
                patched = True
        new_axes.append(ax)

    if match is None:
        detected = _detect_axis_increment(volume_path, axis, ib, xb)
        stem = os.path.splitext(os.path.basename(volume_path))[0]
        match = {
            "name": f"{'InLine' if axis == 'inline' else 'XLine'}_{stem}",
            "regex": r"(?!)",   # matches no filename: this entry only supplies
                                # the volume and step for volume-based reads
            "segyio_axis": axis, "survey": stem, "volume": volume_path,
            "iline_byte": ib, "xline_byte": xb,
            "increment": detected or 1,
        }
        new_axes.append(match)
        patched = True
        if verbose:
            print(f"  2.5D: no {axis} entry for {os.path.basename(volume_path)} in this model's "
                  f"settings -- added one, native step {match['increment']} read from the header"
                  + ("" if detected else " (header unreadable -- assumed 1)") + ".")

    if increment is not None and match.get("increment") != increment:
        if verbose:
            print(f"  2.5D: overriding {match['name']} step {match.get('increment')} -> {increment} "
                  f"(from the increment argument).")
        match["increment"] = increment
        patched = True

    new_cfg = copy.copy(cfg)
    new_cfg.line_axes = new_axes
    if getattr(cfg, "predict_volume_path", None) != volume_path:
        new_cfg.predict_volume_path = volume_path
        patched = True
    if verbose:
        print(f"  2.5D context for {axis}s of {os.path.basename(volume_path)}: axis entry "
              f"{match['name']}, neighbours every {match['increment']} line(s).")
    return new_cfg, patched


def require_real_context(line, cfg, where=""):
    """
    Stop before a long volume run if 2.5D is on but the first line found NO
    real neighbour at all. Every channel would then be a copy of the centre
    line -- input the model never saw in training -- and a whole cube built
    that way is quietly worse, not visibly broken. A line at the edge of a
    survey still finds neighbours on one side, so zero means misconfiguration.
    """
    if getattr(cfg, "use_25d", False) and getattr(line, "context_found", None) == 0:
        raise RuntimeError(
            f"2.5D is on but {line.name}{where} found no neighbour lines at all -- every input "
            f"channel would be a copy of the centre line. Stopping before predicting the rest. "
            f"Check the '2.5D context for ...' line printed above: the axis entry must point at "
            f"the volume being predicted, with that survey's native line step.")


def compute_volume_norm_stats(f, axis, numbers, cfg, max_samples_per_line=200_000,
                              max_lines=300, verbose=True):
    """
    One normalization (center, scale, clip_limit) shared by every line
    predicted from a volume, pooled across a sample of those lines. Without
    this, each line normalizes independently and adjacent predicted lines
    show visible banding -- a real problem once you assemble them into a
    cube. With no horizons there is no ROI to restrict pooling to, so
    samples are drawn from the whole cropped window of each line.

    At most max_lines lines, evenly spaced across the request, are read.
    Percentile statistics settle long before that many lines, and reading
    every line of a large range (thousands of lines) would both add a full
    extra pass over the volume and hold hundreds of millions of samples in
    RAM at once. None reads every requested line.
    """
    numbers = list(numbers)
    n_requested = len(numbers)
    if max_lines and n_requested > max_lines:
        pick = np.unique(np.linspace(0, n_requested - 1, max_lines).round().astype(int))
        numbers = [numbers[i] for i in pick]
    pooled = []
    for number in numbers:
        got = _read_line_from_open_volume(f, axis, number)
        if got is None:
            continue
        seismic_full = got[0]
        z = _crop_window(seismic_full, cfg, verbose=False)
        if z is None:
            continue
        seis = z["seismic"]
        if getattr(cfg, "mask_no_data_zones", False):
            nd = detect_no_data_mask(seis, verbose=False, **no_data_kwargs(cfg))
            vals = seis[~nd]
        else:
            vals = seis.ravel()
        if vals.size == 0:
            continue
        if vals.size > max_samples_per_line:
            step = int(np.ceil(vals.size / max_samples_per_line))
            vals = vals[::step]
        pooled.append(vals)

    if not pooled:
        raise ValueError(f"compute_volume_norm_stats: no usable line in {axis} {numbers}.")

    pooled = np.concatenate(pooled)
    lim = max(float(np.percentile(np.abs(pooled), cfg.clip_percentile)), 1e-8)
    clipped = np.clip(pooled, -lim, lim)
    center = float(clipped.mean())
    scale = max(float(clipped.std()), 1e-8)
    if verbose:
        print(f"Volume-wide normalization from {pooled.size} pooled samples across "
              f"{len(numbers)} of {n_requested} requested line(s): center={center:.4f} "
              f"scale={scale:.4f} clip={lim:.4f}")
    return center, scale, lim


def volume_norm_stats(volume_path, cfg, iline_byte=189, xline_byte=193, n_lines=300,
                      cache_dir=None, verbose=True):
    """
    Normalization statistics (center, scale, clip_limit) for a WHOLE survey
    volume, for cfg.normalization == "volume": the same clipped z-score as
    normalize_for_line, but pooled over n_lines inlines spread evenly across
    the volume's full inline range (compute_volume_norm_stats does the
    pooling). The sample of lines depends only on the volume, never on
    which lines are trained on or predicted, so training, scoring and
    prediction on this volume all get exactly the same numbers.

    Cached as JSON in cache_dir (keyed on the volume's name, size and
    modification time and on every setting that affects the statistics), so
    the volume is read once.
    """
    st = os.stat(volume_path)
    key = dict(volume=os.path.basename(volume_path), size=st.st_size, mtime=int(st.st_mtime),
               clip_percentile=cfg.clip_percentile, n_lines=n_lines,
               mask_no_data_zones=bool(getattr(cfg, "mask_no_data_zones", False)),
               no_data_threshold_ratio=getattr(cfg, "no_data_threshold_ratio", 0.02),
               max_no_data_fraction=getattr(cfg, "max_no_data_fraction", 0.6),
               no_data_margin=getattr(cfg, "no_data_margin", 3),
               no_data_top=no_data_kwargs(cfg))
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        import hashlib
        tag = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]
        cache = os.path.join(cache_dir, f"{os.path.splitext(key['volume'])[0]}__norm_stats_{tag}.json")
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as fh:
                saved = json.load(fh)
            if saved.get("key") == key:
                if verbose:
                    c, s, lim = saved["stats"]
                    print(f"Volume-wide normalization for {key['volume']} (cached): "
                          f"center={c:.4f} scale={s:.4f} clip={lim:.4f}")
                return tuple(saved["stats"])
    with open_volume(volume_path, iline_byte, xline_byte) as f:
        stats = compute_volume_norm_stats(f, "inline", list(f.ilines), cfg,
                                          max_lines=n_lines, verbose=verbose)
    if cache:
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump({"key": key, "stats": list(stats)}, fh, indent=1)
    return tuple(stats)


def export_volume_line_segy(out_path, section, line, axis, number, sample_format=5,
                            crop_to_window=False):
    """
    Write a 2D array as a standalone SEG-Y, constructing headers from
    scratch -- used for lines built via build_line_from_volume(), which
    have no standalone source file for export_section_segy() to clone
    headers from.

    Requires `line.trace_xy`, `line.z_start`, and `line.varying_axis_numbers`
    to be set (true for any line built by build_line_from_volume).

    crop_to_window=False (default): `section` must be the FULL
    (line.n_samples_full, n_traces) array (e.g. via to_full_section()) --
    sample axis starts at line.z_start, matching the source amplitude
    volume's own depth/time axis exactly, so this file overlays directly
    against it in Petrel with zero repositioning.

    crop_to_window=True: `section` is instead just the CROPPED-WINDOW array
    (line.shape[0], n_traces) -- e.g. pred_export BEFORE to_full_section is
    applied -- and the sample axis starts at line.z_start + line.row_offset
    * line.sample_interval instead of at line.z_start. Only the ROI window
    (plus whatever margin was cropped in) is genuinely evaluated data;
    everything outside it is real no-data, which is why a full-section
    export can be heavily dominated by the -1
    sentinel. Cropping removes nearly all of that, at the cost of the file
    no longer starting at the same depth/time as the source amplitude
    volume -- still correctly positioned via its own header (any SEG-Y
    reader places it right), just not the same length for a side-by-side
    same-length overlay.

    sample_format=5 is IEEE float32, matching what this pipeline computes
    (predicted-class maps, probability grids). This is a standard SEG-Y rev1
    format widely read by modern software including Petrel, but differs from
    how the source volume itself is likely stored (often IBM float) -- if
    your Petrel version is old enough to reject IEEE float SEG-Y, that would
    be the first thing to check.
    """
    if line.trace_xy is None or line.varying_axis_numbers is None:
        raise ValueError("export_volume_line_segy needs line.trace_xy and "
                         "line.varying_axis_numbers -- this line wasn't built by "
                         "build_line_from_volume().")

    n_samples = section.shape[0] if crop_to_window else line.n_samples_full
    z0 = line.z_start + (line.row_offset * line.sample_interval if crop_to_window else 0.0)
    if crop_to_window and section.shape[0] != line.shape[0]:
        raise ValueError(f"crop_to_window=True expects a cropped-window array "
                         f"({line.shape[0]} rows, this line's own window height), got "
                         f"{section.shape[0]} rows -- did you accidentally pass a "
                         f"to_full_section() result instead of the array before it?")

    n_traces = section.shape[1]
    if n_traces != len(line.varying_axis_numbers):
        raise ValueError(f"section has {n_traces} traces but line has "
                         f"{len(line.varying_axis_numbers)} -- shape mismatch.")

    spec = segyio.spec()
    spec.sorting = 2
    spec.format = sample_format
    spec.samples = z0 + np.arange(n_samples) * line.sample_interval
    spec.tracecount = n_traces

    # DelayRecordingTime (byte 109) is what actually positions the trace at
    # z0 -- spec.samples' array VALUES above are only used by segyio.create
    # to determine sample count/interval for the binary header; the
    # starting offset is silently dropped unless this field is set on every
    # trace too. Confirmed by direct round-trip test before relying on it.
    # Signed int16 (SEG-Y rev0/1): -32768..32767 ms. Comfortably covers this
    # survey's depth range, but would silently wrap on something deeper --
    # checked explicitly rather than trusting it quietly fits.
    delay = int(round(z0))
    if not (-32768 <= delay <= 32767):
        raise ValueError(f"z0={z0} rounds to {delay}, outside DelayRecordingTime's "
                         f"signed 16-bit range (-32768..32767 ms) -- would silently "
                         f"wrap and mis-position every trace in this file.")

    inline_field, xline_field = segyio.TraceField.INLINE_3D, segyio.TraceField.CROSSLINE_3D

    with segyio.create(out_path, spec) as f:
        for i in range(n_traces):
            hdr = {
                segyio.TraceField.TRACE_SEQUENCE_LINE: i + 1,
                segyio.TraceField.CDP_X: int(round(line.trace_xy[i, 0])),
                segyio.TraceField.CDP_Y: int(round(line.trace_xy[i, 1])),
                segyio.TraceField.SourceGroupScalar: 1,
                segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(round(line.sample_interval * 1000)),
                segyio.TraceField.DelayRecordingTime: delay,
            }
            if axis == "crossline":
                hdr[inline_field] = int(line.varying_axis_numbers[i])
                hdr[xline_field] = int(number)
            else:
                hdr[inline_field] = int(number)
                hdr[xline_field] = int(line.varying_axis_numbers[i])
            f.header[i] = hdr
            f.trace[i] = section[:, i].astype(np.float32)
        f.bin[segyio.BinField.Interval] = int(round(line.sample_interval * 1000))
    return True


# =============================================================================
#  Annotation persistence
# =============================================================================

def annotation_path(annot_dir, line):
    return os.path.join(annot_dir, f"{line.name}__annot.npz")


def save_annotation(annot_dir, line):
    """
    Save the current annotation, always keeping ONE rolling backup
    (`<name>.npz.bak`) of whatever was there immediately before this save --
    independent of load_annotation's shape-migration backup, which only
    fires on a detected mismatch. This one fires on every save,
    unconditionally, so a bad save (blank after a napari mishap, an
    accidental erase, any future version of the exact bug that motivated
    this) can always be undone by restoring the .bak, not just the specific
    case that's already been seen.
    """
    os.makedirs(annot_dir, exist_ok=True)
    p = annotation_path(annot_dir, line)
    if os.path.exists(p):
        shutil.copy2(p, p + ".bak")
    np.savez_compressed(p, annot=line.annot, row_offset=line.row_offset,
                        shape=np.array(line.shape))

    summary = line.paint_summary()
    print(f"Saved {p}")
    for name, s in summary.items():
        if name.startswith("_"):
            continue
        print(f"  {name:<20s} painted: {s['total']:>7d} px  "
              f"({s['pct_of_window']:.2f}% of window)")
    unpainted = [name for name, s in summary.items()
                if not name.startswith("_") and s["total"] == 0]
    if unpainted:
        print(f"  NOTE: no pixels painted yet for {unpainted}. Every class needs real "
              f"paint to be learned -- nothing defaults automatically anymore.")
    return p


def load_annotation(annot_dir, line):
    """
    Restore a saved annotation onto a line. Returns True if one was found
    and applied.

    If the saved annotation's shape doesn't match the line's current crop
    window (e.g. after the window construction settings changed), this does
    NOT just refuse and lose your work -- it aligns
    by ABSOLUTE ROW POSITION instead: row r of the saved array is really
    row (saved_row_offset + r) of the full section, so that's where it
    belongs in the CURRENT array too, regardless of whether the current
    window is taller, shorter, or shifted. Rows/traces that don't overlap
    the new window are simply left unpainted -- nothing is invented, and
    nothing that still fits is discarded. If there's no overlap at all
    (this isn't really the same line, or the trace count itself changed),
    it refuses and says so clearly instead of applying nonsense.

    The very first time a mismatch is found, the original file is backed
    up (`<name>.npz.bak`) before anything gets a chance to overwrite it in
    the new shape -- a safety net in case your specific data hits a case
    this migration doesn't handle the way you'd want.
    """
    p = annotation_path(annot_dir, line)
    if not os.path.exists(p):
        return False
    with np.load(p) as d:   # closes the file -- an open handle can lock it on Windows
        saved_annot = d["annot"].astype(np.uint8)
        saved_row_offset = int(d["row_offset"])
        saved_shape = tuple(int(x) for x in d["shape"])

    if saved_shape == line.shape and saved_row_offset == line.row_offset:
        line.annot = saved_annot
        return True

    saved_h, saved_w = saved_shape
    cur_h, cur_w = line.shape
    if saved_w != cur_w:
        print(f"  WARNING: saved annotation for {line.name} has a different "
              f"trace count ({saved_w} vs {cur_w}) -- NOT loaded. This usually "
              f"means the underlying SEG-Y file itself changed, not just the "
              f"crop window. Delete {p} if you want to start fresh.")
        return False

    # Row r of the saved array = absolute row (saved_row_offset + r) of the
    # full section. In the current array, that same absolute row sits at
    # (saved_row_offset + r) - line.row_offset.
    shift = saved_row_offset - line.row_offset
    src_lo, src_hi = max(0, -shift), min(saved_h, cur_h - shift)
    if src_hi <= src_lo:
        print(f"  WARNING: saved annotation for {line.name} doesn't overlap the "
              f"current crop window at all -- NOT loaded. Delete {p} if this is "
              f"unexpected, or re-annotate.")
        return False

    backup_path = p + ".bak"
    if not os.path.exists(backup_path):
        shutil.copy2(p, backup_path)

    dst_lo, dst_hi = src_lo + shift, src_hi + shift
    new_annot = np.zeros(line.shape, dtype=np.uint8)
    new_annot[dst_lo:dst_hi, :] = saved_annot[src_lo:src_hi, :]
    line.annot = new_annot

    n_recovered = int((saved_annot[src_lo:src_hi, :] != PAINT_UNSET).sum())
    n_total = int((saved_annot != PAINT_UNSET).sum())
    n_lost = n_total - n_recovered
    lost_note = (f", {n_lost} px fell outside the new window and were lost "
                f"(original backed up to {backup_path})" if n_lost else "")
    print(f"  NOTE: {line.name}'s crop window changed shape since this was saved "
          f"(saved {saved_shape}, now {line.shape}) -- realigned by absolute row "
          f"position instead of discarded. {n_recovered}/{n_total} painted px "
          f"recovered{lost_note}.")
    return True


# =============================================================================
#  Interactive annotation (blocking)
# =============================================================================

def display_aspect(line, vertical_exaggeration=1.0):
    """
    matplotlib imshow `aspect` value that renders `line.seismic` (row=sample,
    col=trace, both plain pixel-index axes) at a controlled vertical
    exaggeration relative to TRUE scale (VE=1 means one sample-interval of
    depth/time looks the same physical size on screen as one trace-spacing
    of distance). VE=2 makes vertical features look twice as tall relative
    to their true horizontal extent as they really are -- a deliberate,
    known exaggeration, not whatever aspect='auto' happens to produce for a
    given figure size.
    """
    return vertical_exaggeration * line.sample_interval / max(line.trace_spacing, 1e-9)


def napari_scale(line, vertical_exaggeration=1.0):
    """
    (row_scale, col_scale) for napari's `scale=` kwarg, giving the same
    controlled vertical exaggeration as display_aspect(). Pass the SAME
    value to every layer added to a given viewer (image, labels, shapes) or
    they will misalign.
    """
    return (vertical_exaggeration * line.sample_interval, line.trace_spacing)


def _set_napari_label_colors(layer, hex_color_dict):
    """
    Apply hex_color_dict (paint value -> '#rrggbb') to a napari Labels
    layer. Tries the modern DirectLabelColormap API first, falls back to
    the older plain-dict `.color =` assignment for an older napari install
    -- the exact API for this has changed across napari versions, and this
    project's environment couldn't be verified directly against a live
    napari session from here.

    Unlike a bare try/except that silently does nothing on failure (what
    this replaced -- it "succeeded" with no exception, but the colors
    visibly never changed), this VERIFIES the result by reading back a
    label's actual rendered color afterward and prints a clear pass/fail --
    a silent no-op should be impossible to miss in the console now.
    """
    def _hex_to_rgba(h):
        h = h.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        return np.array([r, g, b, 1.0])

    rgba_dict = {k: _hex_to_rgba(v) for k, v in hex_color_dict.items()}

    applied = False
    try:
        from napari.utils.colormaps import DirectLabelColormap
        full_dict = dict(rgba_dict)
        full_dict[0] = np.zeros(4)      # unpainted -- fully transparent
        full_dict[None] = np.zeros(4)   # anything else -- fully transparent
        layer.colormap = DirectLabelColormap(color_dict=full_dict)
        applied = True
    except Exception as e1:
        try:
            layer.color = dict(hex_color_dict)
            applied = True
        except Exception as e2:
            print(f"  NOTE: could not set custom napari label colors -- tried the modern "
                 f"colormap API ({e1}) and the older .color dict API ({e2}), both failed. "
                 f"Falling back to napari's own default colors. Display-only; painting "
                 f"still works normally.")

    if applied:
        try:
            layer.refresh()
        except Exception:
            pass
        # Verify by reading back a label's ACTUAL rendered color, rather
        # than trusting the assignment silently "succeeded".
        try:
            import napari
            check_label = next(iter(hex_color_dict))
            expected = _hex_to_rgba(hex_color_dict[check_label])
            actual = layer.get_color(check_label)
            matches = actual is not None and np.allclose(np.asarray(actual)[:3],
                                                          expected[:3], atol=0.05)
            print(f"  napari {napari.__version__}: custom label colors "
                 f"{'CONFIRMED applied' if matches else 'requested but NOT confirmed'} "
                 f"(label {check_label} renders as "
                 f"{None if actual is None else np.round(np.asarray(actual), 2)}, "
                 f"expected ~{np.round(expected, 2)})")
        except Exception as e3:
            print(f"  (could not verify napari label colors: {e3})")


def build_annotation_viewer(line, brush_size=4, title=None, vertical_exaggeration=1.0):
    """
    Open a napari viewer set up for painting every configured class on one
    line, displayed at a controlled vertical exaggeration (see
    napari_scale()). No horizon layers -- the only layers are the seismic
    image and the paint layer, both at the SAME scale so they stay aligned
    as you zoom.

    Paint values are the configured class indices shifted by one, because
    napari reserves label 0 for "unpainted": class 0 is painted as 1, class 1
    as 2, and so on (see PAINT_NAMES for the live mapping, which is printed
    on the viewer's status bar too). Unpainted (0) is IGNORED in training --
    never defaulted to any class.

    The brush starts on the configured TARGET class, since that is normally
    the one being painted most and the one the run is judged on.
    """
    import napari

    scheme = require_scheme()
    sc = napari_scale(line, vertical_exaggeration)

    viewer = napari.Viewer(title=title or f"Class annotation - {line.name}")
    viewer.add_image(line.seismic, name="Seismic", colormap=napari_seismic_colormap(),
                     contrast_limits=(-SEISMIC_DISPLAY_LIMIT, SEISMIC_DISPLAY_LIMIT), scale=sc)

    annot_layer = viewer.add_labels(line.annot.copy(), name="Classes", opacity=0.7, scale=sc)
    _set_napari_label_colors(annot_layer, NAPARI_PAINT_COLORS)
    annot_layer.selected_label = scheme.class_to_paint[scheme.target_class]
    annot_layer.brush_size = brush_size
    annot_layer.mode = "paint"
    viewer.layers.selection.active = annot_layer
    return viewer, annot_layer


def block_until_viewer_closed(viewer, poll=0.05):
    """
    Halt execution until the napari window is closed.

    Pumps Qt events directly rather than calling napari.run(), so this blocks
    correctly whether or not Spyder's Qt event loop (%gui qt) is already
    running -- napari.run() returns instantly in that case, which is not
    what we want here.

    Ctrl+C in the console also releases the block, keeping whatever has been
    painted so far.
    """
    import time
    try:
        from qtpy.QtWidgets import QApplication
    except Exception:
        QApplication = None

    app = QApplication.instance() if QApplication is not None else None
    qt_win = getattr(getattr(viewer, "window", None), "_qt_window", None)

    if app is None or qt_win is None:
        import napari
        print("  (falling back to napari.run(); close the window to continue)")
        napari.run()
        return

    try:
        while True:
            try:
                if not qt_win.isVisible():
                    break
            except RuntimeError:
                break               # underlying Qt object already destroyed
            app.processEvents()
            time.sleep(poll)
    except KeyboardInterrupt:
        print("  Interrupted -- keeping what was painted and moving on.")


def annotate_line(line, annot_dir, brush_size=4, autosave=True, vertical_exaggeration=1.0):
    """
    Open napari on `line`, WAIT for the window to be closed, then copy the
    painted labels back onto the line and save them.
    """
    before = line.paint_summary()
    print(f"\n  Opening napari for {line.name}  shape={line.shape}")
    if any(s["total"] for s in before.values()):
        print("  Already painted:", {n: s["total"] for n, s in before.items() if s["total"]})
    scheme = require_scheme()
    legend = "  ".join(f"{c.paint_value}={c.name}" for c in scheme.classes)
    print(f"  Labels layer: {legend}  0=erase")
    print(f"  Brush starts on {scheme.name_of(scheme.target_class)} (the configured target class).")
    print("  Nothing is assumed -- paint EVERY class you want the model to learn.")
    print("  Unpainted pixels are ignored, not defaulted to any class. A class with zero")
    print("  paint cannot be learned at all.")
    print("  You can paint any class anywhere in the ROI -- there is no zone restriction;")
    print("  paint what you actually see.")
    print("  CLOSE THE WINDOW when done -- the script resumes then.")

    viewer, annot_layer = build_annotation_viewer(line, brush_size,
                                                  vertical_exaggeration=vertical_exaggeration)
    block_until_viewer_closed(viewer)

    line.annot = np.ascontiguousarray(annot_layer.data).astype(np.uint8)
    try:
        viewer.close()
    except Exception:
        pass

    if autosave:
        save_annotation(annot_dir, line)
    return line



# =============================================================================
#  Dataset
# =============================================================================

def apply_contact_ignore_band(labels, px, pairs):
    """
    Copy of `labels` with a band along painted contacts set to IGNORE_INDEX:
    for each (a, b) in `pairs`, every pixel of class a within `px` pixels of
    a painted b pixel, and every b pixel within `px` of an a pixel. So the
    band is up to 2*px wide, half on each side of the drawn boundary.

    Keep px well below half the thickness of the thinnest painted class, or
    the band erases its core from the training labels.
    """
    if not px or not pairs:
        return labels
    out = labels.copy()
    st = _disk(px)
    for a, b in pairs:
        is_a, is_b = labels == a, labels == b
        if not (is_a.any() and is_b.any()):
            continue
        near_a = ndi.binary_dilation(is_a, structure=st)
        near_b = ndi.binary_dilation(is_b, structure=st)
        out[(is_a & near_b) | (is_b & near_a)] = IGNORE_INDEX
    return out


class SegmentationPatchDataset(Dataset):
    """
    Patches drawn from one or more SeismicLines.

    Patches are kept based on LABEL density, not ROI geometry: since nothing
    defaults automatically, a patch can sit in a perfectly valid region and
    still contain zero real supervision if that stretch wasn't painted.
    min_label_frac is the minimum fraction of a patch's pixels that must
    carry an actual paint-derived label (not IGNORE_INDEX) to be used.

    Patches containing any configured MINORITY class are repeated
    `pos_oversample` times, the cheapest effective counterweight to class
    imbalance.

    ignore_band=(px, pairs) is for TRAINING only: along every painted contact
    between the two classes of each pair in `pairs` (class indices), pixels
    within `px` of the contact, on both sides, become IGNORE_INDEX -- the
    loss doesn't judge exactly where a hard-to-paint boundary was drawn (see
    apply_contact_ignore_band). Never use it on validation data.

    exclusive=True is for VALIDATION: every painted pixel is scored exactly
    once. Where patches overlap, a pixel belongs to the first patch that
    covers it and is IGNORE_INDEX in the others, so overlap no longer counts
    some pixels several times in the metrics. Any patch holding at least one
    painted pixel it owns is kept (min_label_frac doesn't apply), so no
    painted pixel is left out of the score. Use with stride=patch to keep
    the overlap (and the wasted forward passes) small.
    """

    def __init__(self, lines, patch, stride, min_label_frac=0.05,
                 pos_oversample=4, augment=False, exclusive=False, ignore_band=None):
        self.lines = lines
        self.p = patch
        self.augment = augment
        self.labels = [ln.labels() for ln in lines]
        if ignore_band:
            self.labels = [apply_contact_ignore_band(y, *ignore_band) for y in self.labels]
        self.not_owned = {}   # (li, r, c) -> bool mask of pixels another patch owns

        self.coords = []
        for li, ln in enumerate(lines):
            h, w = ln.shape
            y = self.labels[li]
            rows = list(range(0, max(h - patch, 0) + 1, stride))
            if rows and rows[-1] != h - patch and h >= patch:
                rows.append(h - patch)
            cols = list(range(0, max(w - patch, 0) + 1, stride))
            if cols and cols[-1] != w - patch and w >= patch:
                cols.append(w - patch)
            covered = np.zeros((h, w), dtype=bool) if exclusive else None
            for r in rows:
                for c in cols:
                    tile_y = y[r:r + patch, c:c + patch]
                    if exclusive:
                        taken = covered[r:r + patch, c:c + patch]
                        if not ((tile_y != IGNORE_INDEX) & ~taken).any():
                            continue
                        if taken.any():
                            self.not_owned[(li, r, c)] = taken.copy()
                        covered[r:r + patch, c:c + patch] = True
                        self.coords.append((li, r, c))
                        continue
                    if (tile_y != IGNORE_INDEX).mean() < min_label_frac:
                        continue
                    reps = pos_oversample if np.isin(tile_y, MINORITY_CLASSES).any() else 1
                    self.coords.extend([(li, r, c)] * reps)

    def class_pixel_counts(self):
        counts = np.zeros(N_CLASSES, dtype=np.int64)
        for li, r, c in set(self.coords):
            tile = self.labels[li][r:r + self.p, c:c + self.p]
            for k in range(N_CLASSES):
                counts[k] += int((tile == k).sum())
        return counts

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        li, r, c = self.coords[i]
        ln = self.lines[li]
        if ln.context is not None:
            x = ln.context[:, r:r + self.p, c:c + self.p].copy()   # (C, p, p), 2.5D
        else:
            x = ln.seismic[r:r + self.p, c:c + self.p][None, ...].copy()   # (1, p, p)
        y = self.labels[li][r:r + self.p, c:c + self.p].astype(np.int64)
        not_owned = self.not_owned.get((li, r, c))
        if not_owned is not None:
            y[not_owned] = IGNORE_INDEX

        flip = self.augment and np.random.rand() < 0.5
        if flip:
            # Lateral flip only. A vertical flip would invert the
            # stratigraphy and a sign flip would destroy physically
            # meaningful polarity.
            x = x[:, :, ::-1].copy()
            y = y[:, ::-1].copy()
        # Gain jitter and additive noise are NOT applied here any more: they
        # are applied to the whole batch on the GPU by amplitude_augment(),
        # called from train_model. Same augmentation, same distributions --
        # but generating ~400k Gaussian samples per patch on one CPU thread
        # took ~1 s per batch of 128 with 11-channel 2.5D input and left the
        # GPU idle half the time; on the GPU it is effectively free.

        return torch.from_numpy(x).float(), torch.from_numpy(y).long()


def amplitude_augment(x, gain_range=(0.9, 1.1), noise_std=0.03, log_gain=False):
    """
    Physical-amplitude augmentation for a training batch already on the
    device: each patch is scaled by one random gain drawn from gain_range
    (the same gain for all its 2.5D channels), then independent Gaussian
    noise with std noise_std is added to every sample. Identical to the
    per-patch CPU augmentation it replaces, just vectorized on the GPU.

    The gain is uniform in gain_range, or with log_gain=True uniform in
    log(gain) -- for wide ranges, so that x0.6 and x1/0.6 are equally likely.
    """
    shape = (x.shape[0],) + (1,) * (x.dim() - 1)
    if log_gain:
        lo, hi = math.log(gain_range[0]), math.log(gain_range[1])
        gain = torch.empty(shape, device=x.device, dtype=x.dtype).uniform_(lo, hi).exp_()
    else:
        gain = torch.empty(shape, device=x.device, dtype=x.dtype).uniform_(*gain_range)
    return x * gain + torch.randn_like(x) * noise_std


def rotate_augment(x, y, max_deg):
    """
    Rotate every patch of a training batch (already on the device) by its own
    random angle, uniform in [-max_deg, +max_deg] -- shows the network more
    dips than the sections contain (folded layers, steep flanks). All 2.5D channels of a patch get the same rotation.

    Seismic: bilinear, reflected at the edges. Labels: nearest neighbour (no
    blended classes); the corners the rotation brings in from outside the
    patch become IGNORE_INDEX, so the loss never judges invented labels.
    The angle is in pixel space: with unequal sample and trace spacing it is
    a slightly different true angle, which doesn't matter for augmentation.
    """
    if not max_deg:
        return x, y
    n, _, h, w = x.shape
    theta = (torch.rand(n, device=x.device) * 2 - 1) * math.radians(max_deg)
    cos, sin = torch.cos(theta), torch.sin(theta)
    # affine_grid works in normalised [-1, 1] coordinates; scale the
    # off-diagonal terms so a non-square patch still rotates rigidly.
    mat = torch.zeros(n, 2, 3, device=x.device, dtype=torch.float32)
    mat[:, 0, 0] = cos
    mat[:, 0, 1] = -sin * h / w
    mat[:, 1, 0] = sin * w / h
    mat[:, 1, 1] = cos
    grid = F.affine_grid(mat, (n, 1, h, w), align_corners=False)
    x_rot = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="reflection",
                          align_corners=False).to(x.dtype)
    y_f = y.float().unsqueeze(1)
    y_rot = F.grid_sample(y_f, grid, mode="nearest", padding_mode="zeros",
                          align_corners=False)
    inside = F.grid_sample(torch.ones_like(y_f), grid, mode="nearest", padding_mode="zeros",
                           align_corners=False)
    y_rot = y_rot.squeeze(1).round().long()
    y_rot[inside.squeeze(1) < 0.5] = IGNORE_INDEX
    return x_rot, y_rot


# =============================================================================
#  Training data: several patch sizes in one run
# =============================================================================

def train_patch_sizes(cfg):
    """The training patch sizes: cfg.train_patch_sizes, or just cfg.patch."""
    sizes = sorted(set(getattr(cfg, "train_patch_sizes", None) or [cfg.patch]))
    bad = [s for s in sizes + [cfg.patch] if s % 32]
    if bad:
        raise ValueError(f"patch sizes must be multiples of 32 (the encoder halves the "
                         f"resolution 5 times), got {bad}")
    return sizes


def batch_size_for(cfg, size):
    """
    Batch size for patches of `size`: cfg.batch_size is for the smallest
    training size, larger patches get proportionally fewer per batch so every
    batch holds about the same number of pixels (same GPU memory and time).
    """
    s0 = train_patch_sizes(cfg)[0]
    return max(1, int(round(cfg.batch_size * (s0 / size) ** 2)))


def contact_band_spec(cfg):
    """(px, [(a, b), ...]) for SegmentationPatchDataset(ignore_band=...), or None."""
    px = int(getattr(cfg, "boundary_ignore_px", 0) or 0)
    pairs = getattr(cfg, "boundary_ignore_pairs", None) or []
    if not px or not pairs:
        return None
    return px, [(class_index(a), class_index(b)) for a, b in pairs]


class MultiSizePatchDataset(Dataset):
    """Several SegmentationPatchDatasets, one per patch size; indexed by (k, i)."""

    def __init__(self, datasets):
        self.datasets = list(datasets)
        self.augment = any(d.augment for d in self.datasets)

    def __len__(self):
        return sum(len(d) for d in self.datasets)

    def __getitem__(self, ki):
        k, i = ki
        return self.datasets[k][i]

    def class_pixel_counts(self):
        return self.datasets[0].class_pixel_counts()


class MultiSizeBatchSampler:
    """
    Batches for MultiSizePatchDataset: every batch is one patch size (a batch
    can't mix sizes), sizes interleaved in random order. Each size gets the
    same number of batches per epoch, and batch sizes follow batch_size_for,
    so an epoch processes about as many pixels as a single-size epoch at the
    smallest size: the same time per epoch, split evenly between the sizes.
    Larger sizes have fewer distinct patches; they're drawn without
    replacement while they last, then with.
    """

    def __init__(self, lengths, batch_sizes, n_batches_per_size):
        self.lengths = list(lengths)
        self.batch_sizes = list(batch_sizes)
        self.n = int(max(1, n_batches_per_size))

    def __len__(self):
        return self.n * len(self.lengths)

    def __iter__(self):
        batches = []
        for k, (n_items, b) in enumerate(zip(self.lengths, self.batch_sizes)):
            need = self.n * b
            idx = np.random.permutation(n_items)
            while len(idx) < need:
                idx = np.concatenate([idx, np.random.permutation(n_items)])
            idx = idx[:need]
            batches += [[(k, int(i)) for i in idx[j * b:(j + 1) * b]] for j in range(self.n)]
        for j in np.random.permutation(len(batches)):
            yield batches[j]


def make_train_loader(lines, cfg, device):
    """
    The training DataLoader for `lines`, with every training-data option in
    one place: patch size(s) (cfg.train_patch_sizes, default cfg.patch), the
    contact ignore band (cfg.boundary_ignore_px / boundary_ignore_pairs),
    oversampling and flips. Rotation and amplitude augmentation are applied
    per batch on the GPU in the training loop.

    Several sizes: the stride scales with the size (cfg.stride_train is for
    the smallest), see MultiSizeBatchSampler for how batches are drawn.
    Returns (loader, dataset of the smallest size -- for pixel counts).
    """
    sizes = train_patch_sizes(cfg)
    band = contact_band_spec(cfg)
    s0 = sizes[0]
    dss = []
    for s in sizes:
        stride = max(8, int(round(cfg.stride_train * s / s0 / 8)) * 8)
        dss.append(SegmentationPatchDataset(lines, patch=s, stride=stride,
                                            min_label_frac=cfg.min_label_frac,
                                            pos_oversample=cfg.pos_oversample,
                                            augment=True, ignore_band=band))
    pin = device.type == "cuda"
    nw = getattr(cfg, "num_workers", 0)
    if len(sizes) == 1:
        loader = DataLoader(dss[0], batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                            num_workers=nw, pin_memory=pin, persistent_workers=(nw > 0))
    else:
        n_per_size = len(dss[0]) // (cfg.batch_size * len(sizes))
        sampler = MultiSizeBatchSampler([len(d) for d in dss],
                                        [batch_size_for(cfg, s) for s in sizes], n_per_size)
        loader = DataLoader(MultiSizePatchDataset(dss), batch_sampler=sampler,
                            num_workers=nw, pin_memory=pin, persistent_workers=(nw > 0))
    return loader, dss[0]


# =============================================================================
#  GPU speed settings (P9)
# =============================================================================

# Set by configure_gpu_speed(); read by build_model, the training loop,
# _collect_logits and predict_line.
CHANNELS_LAST = False


def configure_gpu_speed(cudnn_benchmark=False, channels_last=False):
    """
    cudnn_benchmark: cuDNN times several algorithms per convolution shape
    once and keeps the fastest (results can differ in the last bits from
    run to run). channels_last: tensors stored as (N, H, W, C), the layout
    the tensor cores of recent GPUs prefer under mixed precision.
    Both change speed only, not what the network computes.
    """
    global CHANNELS_LAST
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    CHANNELS_LAST = bool(channels_last)


def _to_layout(t):
    return t.contiguous(memory_format=torch.channels_last) if CHANNELS_LAST and t.dim() == 4 else t


# =============================================================================
#  Model and loss
# =============================================================================

# Supported architectures, by canonical name. Aliases are accepted wherever an
# architecture name is given (CFG.archs, build_model) and normalised to these,
# so checkpoint filenames and printed tables always use one spelling.
ARCHITECTURES = ("unet", "unetplusplus", "deeplabv3plus")
_ARCH_ALIASES = {
    "unet": "unet", "u-net": "unet",
    "unetplusplus": "unetplusplus", "unet++": "unetplusplus", "u-net++": "unetplusplus",
    "unetpp": "unetplusplus", "unet_plus_plus": "unetplusplus",
    "deeplabv3plus": "deeplabv3plus", "deeplabv3+": "deeplabv3plus", "deeplab": "deeplabv3plus",
}


def canonical_arch(arch):
    """
    Canonical name for an architecture ('Unet++' -> 'unetplusplus'), or a
    ValueError naming the supported ones. An unknown name must fail loudly:
    silently building some other network under the requested name would
    make a whole comparison quietly wrong.
    """
    key = str(arch).strip().lower().replace(" ", "")
    if key not in _ARCH_ALIASES:
        raise ValueError(f"Unknown architecture {arch!r}. Supported: {list(ARCHITECTURES)} "
                         f"(aliases like 'unet++' and 'deeplabv3+' also work).")
    return _ARCH_ALIASES[key]


def _add_decoder_dropout(model, p):
    """
    Spatial dropout (Dropout2d, rate p) on the output of every decoder block of
    a U-Net / U-Net++. smp builds these without any dropout, so without this
    MC-dropout inference has nothing to sample: every pass is identical and the
    uncertainty map is all zeros.

    Implemented as a forward hook plus a parameter-free submodule rather than
    by rewrapping layers, so the model's state_dict keys are UNCHANGED --
    checkpoints load either way, and turning this on/off never breaks loading.
    Dropout2d (whole feature channels at once) suits convolutional features:
    neighbouring pixels are strongly correlated, so per-pixel dropout barely
    perturbs anything. Returns the number of blocks it was added to.
    """
    blocks = getattr(getattr(model, "decoder", None), "blocks", None)
    if blocks is None:
        raise RuntimeError(
            f"{type(model).__name__} has no decoder.blocks -- this segmentation_models_pytorch "
            f"version lays its decoder out differently, so decoder dropout can't be added. "
            f"Set decoder_dropout=0 or report the smp version.")
    mods = list(blocks.values()) if isinstance(blocks, nn.ModuleDict) else list(blocks)

    def _hook(module, inputs, output):
        return module.mc_dropout(output)

    for b in mods:
        b.mc_dropout = nn.Dropout2d(p)
        b.register_forward_hook(_hook)
    return len(mods)


def build_model(arch="deeplabv3plus", encoder="resnet34", n_classes=None,
                device="cpu", in_channels=1, decoder_dropout=0.0):
    """
    Three decoders, all on the same encoder so a comparison isolates the
    decoder:

      unet           full-resolution skip connections -- each decoder stage
                     is fed the encoder features at the same scale, so fine
                     detail (thin layers) survives the trip down and back.
      unetplusplus   U-Net++ (Zhou et al. 2018): the plain skips are replaced
                     by nested, densely connected convolution blocks that
                     progressively close the semantic gap between encoder and
                     decoder features. Often slightly sharper boundaries;
                     roughly 2x the training time and noticeably more GPU
                     memory than U-Net (lower batch_size on CUDA OOM).
      deeplabv3plus  DeepLabv3+ at output stride 8 (not the default 16).
                     Wide context via atrous (dilated) convolutions, decoded
                     at 1/4 resolution then upsampled. Thin, laterally
                     discontinuous targets are common in this kind of
                     segmentation, and reconstructing them from 1/16-
                     resolution features loses them.

    Unknown names raise (see canonical_arch) rather than falling back to any
    default.

    decoder_dropout > 0 adds spatial dropout after every decoder block of
    U-Net / U-Net++ (see _add_decoder_dropout), which (a) regularizes
    training and (b) is what makes MC-dropout uncertainty work for them --
    smp's U-Net and U-Net++ contain no dropout at all otherwise. DeepLabv3+
    is left as built: it already has dropout (rate 0.5) in its ASPP module.
    It must match between training and loading, so it is recorded in the
    checkpoint's cfg_snapshot (old checkpoints without it load with 0).

    n_classes=None takes the configured scheme's count.

    in_channels > 1 is for 2.5D: stacked neighboring lines as extra input
    channels (see build_context_stack). smp adapts ImageNet-pretrained
    weights to non-3-channel inputs automatically (the exact scheme --
    summing, cycling, or partial random init for channels beyond 3-4 --
    depends on your installed smp version), so pretraining still helps even
    with 5 input channels; it isn't wasted.
    """
    n_classes = resolve_n_classes(n_classes)
    arch = canonical_arch(arch)
    common = dict(encoder_name=encoder, encoder_weights="imagenet",
                  in_channels=in_channels, classes=n_classes)
    if arch == "unet":
        model = smp.Unet(**common)
    elif arch == "unetplusplus":
        model = smp.UnetPlusPlus(**common)
    else:  # "deeplabv3plus" -- canonical_arch guarantees nothing else gets here
        model = smp.DeepLabV3Plus(**common, encoder_output_stride=8)
    if arch in ("unet", "unetplusplus") and decoder_dropout and decoder_dropout > 0:
        _add_decoder_dropout(model, float(decoder_dropout))
    model = model.to(device)
    if CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)
    return model


def soft_dice_loss_multiclass(logits, target, class_ids, ignore_index=IGNORE_INDEX, eps=1.0):
    """Soft Dice averaged over the given classes (one-vs-rest each), ignoring IGNORE_INDEX."""
    prob = torch.softmax(logits, dim=1)
    valid = (target != ignore_index).float()
    total = 0.0
    for c in class_ids:
        t = (target == c).float() * valid
        p = prob[:, c] * valid
        num = 2.0 * (p * t).sum() + eps
        den = p.sum() + t.sum() + eps
        total = total + (1.0 - num / den)
    return total / max(len(class_ids), 1)


class ComboLoss(nn.Module):
    """
    Weighted cross-entropy over every class + soft Dice on the configured
    minority classes only. CE alone tends to collapse the rare classes to
    nothing; Dice on just the classes that matter counteracts that without
    diluting the loss with the majority classes, which CE already handles
    well.

    dice_classes=None takes the configured scheme's minority set.
    """

    def __init__(self, class_weights, dice_classes=None, dice_weight=1.0, device="cpu"):
        super().__init__()
        dice_classes = resolve_minority(dice_classes)
        w = torch.as_tensor(class_weights, dtype=torch.float32, device=device)
        self.ce = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE_INDEX)
        self.dice_classes = dice_classes
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        loss = self.ce(logits, target)
        if self.dice_weight > 0 and self.dice_classes:
            loss = loss + self.dice_weight * soft_dice_loss_multiclass(
                logits, target, self.dice_classes)
        return loss


def choose_balanced_val_split(ln, val_trace_fraction, buffer_traces, patch, n_candidates=300):
    """
    Pick the val-region start trace (v0) for a single-line trace-block split.

    A fixed "rightmost X% of traces" cut can land in a spot with zero pixels
    of a rare class on one side -- then that class's hold-out metrics are
    meaningless (nothing to check against), or crash a
    function like class_amplitude_baseline that requires at least one
    positive example. This searches the ENTIRE valid range of boundaries (a
    rare class can sit anywhere on the line, not necessarily near the
    requested fraction) and picks the one that keeps every minority class
    represented on BOTH sides, breaking ties by closeness to the originally
    requested fraction so the split doesn't wander further than it needs to.

    Returns v0 (train is [0:v0-buffer_traces], val is [v0:]). If no candidate
    achieves full representation on both sides, returns the least-bad one and
    the caller is expected to check and warn -- this function does not raise,
    since "no split works" is a real possibility with very little paint that
    the user needs to see, not have hidden by an exception.
    """
    W = ln.shape[1]
    y = ln.labels()
    target_v0 = W - int(round(W * val_trace_fraction))
    lo = buffer_traces + patch
    hi = W - patch
    if hi <= lo:
        return int(np.clip(target_v0, min(lo, W), max(hi, 0)))

    step = max(1, (hi - lo) // n_candidates)

    best_v0, best_key = None, None
    for v0 in range(lo, hi + 1, step):
        t1 = v0 - buffer_traces
        if t1 < patch:
            continue
        val_counts = np.array([(y[:, v0:] == c).sum() for c in MINORITY_CLASSES])
        train_counts = np.array([(y[:, :t1] == c).sum() for c in MINORITY_CLASSES])
        all_present = bool((val_counts > 0).all() and (train_counts > 0).all())
        # Sort key: fully-represented splits beat partial ones; among those,
        # maximize the WORSE of the two sides' scarcest-class count (so a
        # split that helps val by starving train isn't preferred over one
        # that's merely balanced); break ties by closeness to the fraction
        # the user actually asked for.
        balance = min(int(val_counts.min()), int(train_counts.min()))
        key = (all_present, balance, -abs(v0 - target_v0))
        if best_key is None or key > best_key:
            best_key, best_v0 = key, v0

    return best_v0 if best_v0 is not None else int(np.clip(target_v0, lo, hi))


def compute_class_weights(lines, cap=50.0):
    """
    Inverse-sqrt-frequency class weights from the training lines' PAINTED
    labels, normalized to mean 1 and capped. Raises if a class never occurs --
    it cannot be learned, and silently training without it is worse than
    stopping. With fully manual labeling this applies to every configured
    class, abundant ones included: they all need real paint.
    """
    counts = np.zeros(N_CLASSES, dtype=np.float64)
    for ln in lines:
        y = ln.labels()
        for k in range(N_CLASSES):
            counts[k] += (y == k).sum()

    missing = [CLASS_NAMES[k] for k in range(N_CLASSES) if counts[k] == 0]
    if missing:
        raise ValueError(f"These classes have zero painted pixels: {missing}. "
                         f"Every class needs real paint now -- nothing defaults "
                         f"automatically. Go back and paint at least one example "
                         f"of each in napari.")

    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    w = np.minimum(w, cap)
    return w, counts


# =============================================================================
#  Confusion matrix / metrics
# =============================================================================

def confusion_matrix(pred, true, n_cls, ignore=IGNORE_INDEX):
    """Rows = true label, columns = predicted label."""
    m = true != ignore
    if m.sum() == 0:
        return np.zeros((n_cls, n_cls), dtype=np.int64)
    idx = true[m].astype(np.int64) * n_cls + pred[m].astype(np.int64)
    return np.bincount(idx, minlength=n_cls * n_cls).reshape(n_cls, n_cls)


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    iou = tp / np.maximum(cm.sum(axis=0) + cm.sum(axis=1) - tp, 1)
    present = cm.sum(axis=1) > 0
    # Minority F1 averages only the minority classes that are actually PAINTED
    # in the data being scored. A class with no paint there (e.g. a thin class
    # on a line that has none) has nothing to find: its F1 would be 0 whatever
    # the model does, which caps the score and hides that class from early
    # stopping and bias tuning. Each scored class counts equally.
    _scored = [c for c in MINORITY_CLASSES if present[c]]
    return dict(precision=precision, recall=recall, f1=f1, iou=iou,
                miou=float(iou[present].mean()) if present.any() else 0.0,
                accuracy=float(tp.sum() / max(cm.sum(), 1)),
                minority_f1=float(np.mean([f1[c] for c in _scored])) if _scored else 0.0,
                minority_scored=[CLASS_NAMES[c] for c in _scored],
                present=present,   # per class: painted anywhere in the scored data
                # The single configured TARGET class on its own, so a good
                # pooled minority_f1 can't hide a weak result on the class
                # that actually matters. Usable directly as
                # cfg.selection_metric.
                target_f1=float(f1[TARGET_CLASS]))


# =============================================================================
#  Training
# =============================================================================

# Batches prepared ahead in a background thread (see prefetch_batches).
# 0 = off (load each batch only when the GPU asks for it, the old behaviour).
PREFETCH_BATCHES = 3


def prefetch_batches(loader, depth=None):
    """
    Iterate `loader` with the NEXT batches being prepared in a background
    thread while the GPU works on the current one. With num_workers=0 (needed
    on Windows, see train_segmentation.py) loading and training otherwise
    take turns: measured 0.12 s loading + 0.32 s GPU per batch of 128, so the
    GPU sat idle ~27% of the time.

    A thread, not a worker process: nothing is re-imported or copied, so the
    Windows spawn problem that keeps num_workers at 0 doesn't apply. The
    patch slicing and batch stacking release Python's GIL for most of their
    time, so the two really do overlap. Same batches, same order.

    depth: how many batches to prepare ahead (default PREFETCH_BATCHES);
    0 or None-with-PREFETCH_BATCHES=0 iterates the loader directly.
    """
    depth = PREFETCH_BATCHES if depth is None else int(depth)
    yield from _prefetch(loader, depth)


def prefetch_lines(numbers, build_fn, depth=2):
    """
    Yield (number, build_fn(number)) for each number, in order, with the NEXT
    lines being built in a background thread while the caller predicts the
    current one on the GPU. Building a volume line (read, 2.5D neighbours,
    normalization, no-data mask) is ~0.25 s of CPU work per line that would
    otherwise leave the GPU idle. build_fn may return None (line skipped);
    an exception in it is re-raised here, in the caller's thread.

    build_fn runs ONLY in the background thread, so it can use an open
    segyio handle as long as the caller doesn't use that handle meanwhile.
    depth=0 builds each line in the caller's thread (no overlap).
    """
    yield from _prefetch(((n, build_fn(n)) for n in numbers), depth)


class OrderedBackgroundWorker:
    """
    Runs submitted calls one at a time, IN SUBMISSION ORDER, in a single
    background thread -- for per-line post-processing (despeckle, writing to
    cube accumulators) while the GPU predicts the next line. One thread means
    calls never overlap each other, so code that appends to a cube in line
    order stays correct.

    max_pending bounds how many calls may wait (each holds a line's
    probabilities in RAM); submit() blocks beyond that. An exception raised
    in a call is re-raised in the caller's thread at the next submit() or at
    drain(). max_pending=0 runs every call immediately in the caller's thread.
    Use as a context manager; drain() before reading what the calls produced.
    """

    def __init__(self, max_pending=2):
        from concurrent.futures import ThreadPoolExecutor
        from collections import deque
        self.max_pending = int(max_pending)
        self._pending = deque()
        self._ex = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="postprocess")
                    if self.max_pending > 0 else None)

    def submit(self, fn, *args, **kwargs):
        if self._ex is None:
            fn(*args, **kwargs)
            return
        self._pending.append(self._ex.submit(fn, *args, **kwargs))
        while self._pending and (len(self._pending) > self.max_pending or self._pending[0].done()):
            self._pending.popleft().result()   # re-raises the call's exception, if any

    def drain(self):
        while self._pending:
            self._pending.popleft().result()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.drain()
        finally:
            if self._ex is not None:
                self._ex.shutdown(wait=True)
        return False


def _prefetch(iterable, depth):
    """Iterate `iterable` in a background thread, `depth` items ahead."""
    if depth <= 0:
        yield from iterable
        return

    q = queue.Queue(maxsize=depth)
    done = object()
    stop = threading.Event()
    error = []

    def _put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _worker():
        try:
            for item in iterable:
                if not _put(item):
                    return
        except BaseException as e:   # re-raised in the consuming thread
            error.append(e)
        finally:
            _put(done)

    t = threading.Thread(target=_worker, name="prefetch", daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is done:
                break
            yield item
        if error:
            raise error[0]
    finally:
        stop.set()
        t.join()


@torch.no_grad()
def _collect_logits(model, loader, device, n_classes):
    """Raw logits and true labels for every pixel in a loader, as flat arrays."""
    model.eval()
    logits_all, trues = [], []
    for x, y in prefetch_batches(loader):
        out = model(_to_layout(x.to(device))).permute(0, 2, 3, 1).reshape(-1, n_classes)
        logits_all.append(out.cpu().numpy())
        trues.append(y.numpy().ravel())
    return np.concatenate(logits_all, axis=0), np.concatenate(trues)


# =============================================================================
#  Checkpoints -- self-contained: weights + tuned bias + the exact
#  preprocessing settings used, so a prediction-only script can load one of
#  these and run correctly without re-deriving any of that by hand.
# =============================================================================

# CFG fields that affect how a line is built or a model is applied -- NOT
# paths (those are environment-specific and the person loading the
# checkpoint supplies their own). If you add a new CFG field that changes
# preprocessing or inference behavior, add it here too, or a prediction-only
# script loading this checkpoint won't know to use it.
CFG_SNAPSHOT_KEYS = [
    "max_distance_m", "max_gap_traces", "z_units",
    "clip_percentile", "normalization", "norm_stats",
    "mask_no_data_zones", "no_data_threshold_ratio", "max_no_data_fraction",
    "no_data_top", "no_data_top_threshold", "no_data_top_window", "no_data_top_margin",
    "no_data_top_median",
    "no_data_margin",
    "patch", "stride_infer", "min_object_pixels", "mc_samples",
    "vertical_exaggeration",
    "use_25d", "context_radius", "line_axes",
    "encoder", "decoder_dropout",
]


def snapshot_cfg(cfg):
    """Plain dict of the CFG fields a prediction-only script needs to match."""
    return {k: getattr(cfg, k) for k in CFG_SNAPSHOT_KEYS if hasattr(cfg, k)}


def snapshot_scheme(scheme=None):
    """
    Serialize a class scheme to plain Python types for storage in a
    checkpoint. Records name, colour, index, minority and target flags for
    every class -- everything configure_classes() needs to rebuild it
    exactly.

    Storing the WHOLE scheme, not just the names, is what lets a
    prediction-only host render a checkpoint's output correctly without the
    operator re-entering the scheme by hand and without any chance of a
    colour or a minority flag silently disagreeing with what the model was
    actually trained under.
    """
    scheme = scheme or require_scheme()
    return [dict(name=c.name, color=c.color, index=c.index,
                 minority=c.minority, target=(c.index == scheme.target_class))
            for c in scheme.classes]


def scheme_from_checkpoint(ckpt):
    """
    Rebuild the ClassScheme a checkpoint was trained under, WITHOUT
    installing it as the active scheme (use configure_classes() for that).
    Returns None if the checkpoint predates scheme recording and carries only
    class_names -- in that case the names are still available on the
    checkpoint itself, but colours and minority flags are not recoverable and
    the caller should fall back to the configured scheme for display.
    """
    defs = ckpt.get("class_scheme")
    return build_class_scheme(defs) if defs else None


def save_checkpoint(path, model, arch, in_channels, n_classes, class_bias, cfg,
                    metrics=None, class_names=None, scheme=None):
    """
    Save a complete, self-contained checkpoint: weights, architecture,
    channel count, tuned per-class bias, the full class scheme, and a
    snapshot of every CFG field that affects preprocessing or inference. A
    prediction-only script loading this never needs to be manually kept in
    sync with the training config -- it reads the authoritative settings
    straight from the file.

    class_names / scheme: the class scheme this model was actually trained
    under. Not decoration -- a scheme can change (a class added, removed,
    reordered, or recoloured) without n_classes necessarily changing too,
    and without this recorded there is no way to tell that apart from a
    checkpoint that is still fully current. Both default to the currently
    configured scheme.
    """
    scheme = scheme or require_scheme()
    torch.save({
        "model_state": model.state_dict(),
        "arch": arch,
        "in_channels": in_channels,
        "n_classes": n_classes,
        "class_names": list(class_names) if class_names is not None else list(scheme.names),
        "class_scheme": snapshot_scheme(scheme),
        "class_bias": np.asarray(class_bias),
        "cfg_snapshot": snapshot_cfg(cfg),
        "metrics": metrics or {},
    }, path)


def resolve_class_indices(class_names, wanted_names):
    """
    Given a checkpoint's OWN class_names (which may differ in order, count,
    or content from the currently configured scheme -- see load_checkpoint),
    return the indices of `wanted_names` WITHIN class_names, by NAME -- never
    by assuming this checkpoint's indices line up with the current scheme's.
    Silently skips any wanted name this checkpoint's scheme doesn't have
    (asking for a class the checkpoint was never trained on just returns
    fewer indices, not an error -- it genuinely doesn't have that class).
    """
    return [class_names.index(n) for n in wanted_names if n in class_names]


def migrate_cfg_snapshot(snap):
    """
    Upgrade a cfg_snapshot dict saved by an older version of this code to the
    current schema, so a checkpoint keeps loading correctly even after the
    surrounding pipeline changes -- the whole point of baking the snapshot in
    was that you shouldn't have to retrain just because a config field got
    renamed or restructured.

    Currently handles: single-axis line_number_regex/line_number_increment
    (pre axis-list 2.5D) -> line_axes, and drops fields belonging to features
    that no longer exist. Add future migrations here the same way, each
    guarded by "if the new key is missing but the old one is there".
    """
    snap = dict(snap)   # never mutate the checkpoint's own dict
    if "line_axes" not in snap and "line_number_regex" in snap:
        snap["line_axes"] = [{
            "name": "line",
            "regex": snap["line_number_regex"],
            "increment": snap.get("line_number_increment", 1),
        }]
    # Majority-class despeckling was removed; drop its settings rather than
    # carrying dead keys forward into the current CFG.
    for dead in ("despeckle_majority_classes", "min_object_pixels_majority"):
        snap.pop(dead, None)
    # Decoder dropout was added later; checkpoints from before were built
    # without it, so they must be rebuilt without it too (otherwise MC passes
    # would apply dropout the model never trained with).
    snap.setdefault("decoder_dropout", 0.0)
    # Volume-wide normalization was added later; older models normalized
    # each line on its own.
    snap.setdefault("normalization", "line")
    snap.setdefault("norm_stats", None)
    # Top-down per-trace no-data (water column) was added later; older
    # models only masked whole quiet rows at the top.
    snap.setdefault("no_data_top", "rows")
    return snap


def load_checkpoint(path, device):
    """
    Load a checkpoint saved by save_checkpoint(). Returns (model, class_bias,
    ckpt_dict) -- ckpt_dict["cfg_snapshot"] has the settings this model was
    trained/validated with (migrated to the current schema if it predates a
    later change); apply them to your inference CFG before calling
    prepare_line, or geometry/normalization won't match what the model saw.

    ckpt_dict["class_names"] is the checkpoint's OWN class scheme, which is
    not guaranteed to match the currently configured one. Use it --
    alongside ckpt_dict["n_classes"] and scheme_from_checkpoint(ckpt) -- for
    anything downstream that labels, colours or indexes this model's output.
    NOT the module-level CLASS_NAMES/N_CLASSES, which reflect the scheme
    configured right now, not necessarily this checkpoint's.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    ckpt["cfg_snapshot"] = migrate_cfg_snapshot(ckpt["cfg_snapshot"])

    if not ckpt.get("class_names"):
        raise ValueError(
            f"{path} records no class_names, so the meaning of its {ckpt['n_classes']} "
            f"output channels cannot be recovered -- there is no safe way to guess which "
            f"class each channel represents. Retrain to get a checkpoint compatible with "
            f"the current pipeline.")

    if SCHEME is not None and list(ckpt["class_names"]) != list(CLASS_NAMES):
        print(f"  {os.path.basename(path)}: trained under a DIFFERENT class scheme than the "
              f"one currently configured --\n"
              f"    checkpoint: {ckpt['class_names']}\n"
              f"    configured: {CLASS_NAMES}\n"
              f"  Still usable -- everything downstream that labels this model's output uses "
              f"its OWN class_names, not the configured scheme -- but its predictions will "
              f"use its scheme's classes and colours. Retrain to get a checkpoint under the "
              f"currently configured scheme.")

    model = build_model(ckpt["arch"], ckpt["cfg_snapshot"]["encoder"], ckpt["n_classes"],
                        device, in_channels=ckpt["in_channels"],
                        decoder_dropout=ckpt["cfg_snapshot"].get("decoder_dropout", 0.0))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["class_bias"], ckpt


def _training_setup(model, cfg, epochs, device):
    """AdamW (separate encoder/decoder learning rates), cosine schedule over
    `epochs`, and the AMP gradient scaler."""
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.lr_encoder},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
         "lr": cfg.lr_decoder},
    ], weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    return optimizer, scheduler, scaler, use_amp


def _train_one_epoch(model, train_loader, criterion, optimizer, scaler, use_amp, device,
                     rotation_deg=0.0, gain_range=(0.9, 1.1), log_gain=False):
    """One pass over the training data; returns the mean training loss."""
    model.train()
    running = seen = 0
    augment = getattr(train_loader.dataset, "augment", False)
    for x, y in prefetch_batches(train_loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if augment:
            x = amplitude_augment(x, gain_range=gain_range, log_gain=log_gain)
            x, y = rotate_augment(x, y, rotation_deg)
        x = _to_layout(x)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        running += loss.item() * x.size(0)
        seen += x.size(0)
    return running / max(seen, 1)


@torch.no_grad()
def _recompute_batchnorm_stats(model, loader, device):
    """
    Re-estimate every BatchNorm layer's running mean/variance with one pass
    over `loader`. Needed after averaging weights: the running statistics
    stored during training belong to the individual epochs' weights, not to
    their average. Same idea as torch.optim.swa_utils.update_bn, but under
    no_grad (update_bn keeps the autograd graph, which runs out of GPU memory
    at this batch size) and with equal weight for every batch.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    saved_momentum = {}
    for bn in bns:
        bn.reset_running_stats()
        saved_momentum[bn] = bn.momentum
        bn.momentum = None            # cumulative average over all batches
    was_training = model.training
    model.train()
    for x, _ in prefetch_batches(loader):
        model(_to_layout(x.to(device, non_blocking=True)))
    for bn in bns:
        bn.momentum = saved_momentum[bn]
    model.train(was_training)


def train_model_fixed(model, train_loader, criterion, cfg, device, epochs, swa_epochs=0,
                      ckpt_path=None):
    """
    Train for exactly `epochs` epochs with no validation data and no early
    stopping -- for the final model, trained on EVERY annotated line once
    k-fold has shown how long training needs to be.

    swa_epochs > 0 averages the weights of the last `swa_epochs` epochs
    (stochastic weight averaging) and then re-estimates the BatchNorm
    statistics for the averaged weights. An average of nearby epochs is
    usually steadier on unseen data than any single one of them, which
    matters here because the k-fold curves are flat after the first few
    epochs: there is no single best epoch to pick, only noise between them.

    Returns (model, history) with history rows (epoch, train_loss, nan, nan,
    nan), the same columns train_model uses, validation columns empty.
    """
    optimizer, scheduler, scaler, use_amp = _training_setup(model, cfg, epochs, device)
    swa_epochs = int(max(0, min(swa_epochs, epochs)))
    swa_start = epochs - swa_epochs + 1
    avg_state, n_avg = None, 0
    history = []
    print(f"\nTraining for a fixed {epochs} epochs on all lines (no validation data)"
          + (f"; averaging the weights of epochs {swa_start}-{epochs}." if swa_epochs > 1 else "."))
    print("epoch |  train loss | time  | weight average")
    print("-" * 44)
    t_train = time.time()
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                      use_amp, device, getattr(cfg, "augment_rotation_deg", 0),
                                      tuple(getattr(cfg, "augment_gain_range", (0.9, 1.1))),
                                      getattr(cfg, "augment_gain_log", False))
        scheduler.step()
        if swa_epochs > 1 and epoch >= swa_start:
            state = model.state_dict()
            if avg_state is None:
                avg_state = {k: v.detach().clone().float() for k, v in state.items()
                             if v.is_floating_point()}
            else:
                for k in avg_state:
                    avg_state[k] += (state[k].float() - avg_state[k]) / (n_avg + 1)
            n_avg += 1
        history.append((epoch, train_loss, np.nan, np.nan, np.nan))
        print(f"{epoch:5d} | {train_loss:11.4f} | {time.time() - t_epoch:4.0f}s | "
              + (f"{n_avg} epoch(s) averaged" if n_avg else "-"), flush=True)

    if n_avg > 1:
        state = model.state_dict()
        for k, v in avg_state.items():
            state[k] = v.to(state[k].dtype)
        model.load_state_dict(state)
        _recompute_batchnorm_stats(model, train_loader, device)
        print(f"Loaded the average of epochs {swa_start}-{epochs} and re-estimated the "
              f"BatchNorm statistics.")
    if ckpt_path:
        torch.save({"model": model.state_dict(), "epoch": epochs, "swa_epochs": n_avg},
                   ckpt_path)
    print(f"Done: {epochs} epochs, {(time.time() - t_train) / 60:.1f} min"
          + (f". Saved to {ckpt_path}" if ckpt_path else ""))
    model.eval()
    return model, np.array(history)


def train_model(model, train_loader, val_loader, criterion, cfg, device,
                ckpt_path="model_best.pt", n_classes=None):
    """
    Train with early stopping on validation minority-class F1 (the mean F1
    over the configured minority classes), not accuracy or mIoU -- both are
    dominated by the majority classes and would keep "improving" while the
    network ignores the classes you actually care about.

    n_classes=None takes the configured scheme's count.
    """
    n_classes = resolve_n_classes(n_classes)
    optimizer, scheduler, scaler, use_amp = _training_setup(model, cfg, cfg.epochs, device)

    best_score, best_epoch, best_state = -1.0, -1, None
    history = []

    # One line per epoch: the score that drives early stopping, then each
    # minority class's own F1 ("-" = class not painted on the validation data,
    # so not scored), then time and a * when this epoch is the new best.
    _mcols = "".join(f" | {CLASS_NAMES[c][:10]:>10}" for c in MINORITY_CLASSES)
    _hdr = (f"epoch |  train loss | val minority F1{_mcols} |  val mIoU |  val acc"
            f" | time  | best")
    print("\n" + _hdr)
    print("-" * len(_hdr))
    t_train = time.time()
    for epoch in range(1, cfg.epochs + 1):
        t_epoch = time.time()
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                                      use_amp, device, getattr(cfg, "augment_rotation_deg", 0),
                                      tuple(getattr(cfg, "augment_gain_range", (0.9, 1.1))),
                                      getattr(cfg, "augment_gain_log", False))
        scheduler.step()

        logits_v, true_v = _collect_logits(model, val_loader, device, n_classes)
        cm = confusion_matrix(logits_v.argmax(1), true_v, n_classes)
        m = metrics_from_cm(cm)
        history.append((epoch, train_loss, m["minority_f1"],
                        m["miou"], m["accuracy"]))

        improved = m["minority_f1"] > best_score
        if improved:
            best_score, best_epoch = m["minority_f1"], epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "epoch": epoch,
                        "minority_f1": best_score}, ckpt_path)

        _scored = set(m["minority_scored"])
        _mvals = "".join(f" | {m['f1'][c]:10.4f}" if CLASS_NAMES[c] in _scored
                         else f" | {'-':>10}" for c in MINORITY_CLASSES)
        print(f"{epoch:5d} | {history[-1][1]:11.4f} | {m['minority_f1']:15.4f}{_mvals} | "
              f"{m['miou']:9.4f} | {m['accuracy']:8.4f} | {time.time() - t_epoch:4.0f}s | "
              f"{'*' if improved else ' '} {best_score:.4f}@{best_epoch}", flush=True)

        if epoch - best_epoch >= cfg.patience:
            print(f"Early stop: no improvement in val minority F1 for {cfg.patience} epochs.")
            break

    model.load_state_dict(best_state)
    _minority = ", ".join(CLASS_NAMES[c] for c in MINORITY_CLASSES)
    print(f"\nBest val minority F1 (mean of {_minority}) = {best_score:.4f} "
          f"at epoch {best_epoch}. Saved to {ckpt_path}  "
          f"[{len(history)} epochs, {(time.time() - t_train) / 60:.1f} min]")
    return model, np.array(history)


def tune_class_bias(model, loader, device, n_classes=None,
                    target_classes=None,
                    bias_range=None, rounds=2):
    """
    Multiclass analogue of tuning a binary decision threshold away from 0.5.

    Adds a per-class constant to the raw logits before argmax and searches,
    by coordinate ascent over `target_classes`, for the bias that maximizes
    mean F1 across those classes on held-out data. A positive bias on a
    minority class trades away some precision on whichever majority class it
    is most often confused with, in exchange for recall on the minority
    class -- usually the trade you want when the minority class is the
    reason the model exists.

    n_classes / target_classes default to the configured scheme's count and
    minority set respectively.

    Returns (bias vector of length n_classes, metrics at that bias).
    """
    n_classes = resolve_n_classes(n_classes)
    logits, true = _collect_logits(model, loader, device, n_classes)
    return tune_bias_from_logits(logits, true, n_classes, target_classes, bias_range, rounds)


def tune_bias_from_logits(logits, true, n_classes=None, target_classes=None,
                          bias_range=None, rounds=2):
    """
    tune_class_bias on logits already collected: (N, n_classes) logits and
    (N,) true labels, IGNORE_INDEX where unpainted. Lets the bias be tuned on
    logits pooled from several models -- e.g. every k-fold model's
    predictions on its own held-out line (out-of-fold), which is far more
    painted data than one validation line, none of it seen in training.
    """
    n_classes = resolve_n_classes(n_classes)
    target_classes = resolve_minority(target_classes)
    if bias_range is None:
        bias_range = np.arange(-3.0, 3.01, 0.25)
    keep = np.asarray(true) != IGNORE_INDEX          # unpainted pixels never score
    logits = np.asarray(logits, dtype=np.float32)[keep]
    true = np.asarray(true)[keep]
    bias = np.zeros(n_classes, dtype=np.float64)

    def score(b):
        pred = (logits + b).argmax(1)
        cm = confusion_matrix(pred, true, n_classes)
        m = metrics_from_cm(cm)
        return m["minority_f1"], m

    best_f1, best_m = score(bias)
    for _ in range(rounds):
        improved = False
        for c in target_classes:
            best_c, best_c_f1 = bias[c], best_f1
            for v in bias_range:
                trial = bias.copy()
                trial[c] = v
                f1, m = score(trial)
                if f1 > best_c_f1:
                    best_c_f1, best_c, best_m = f1, v, m
            if best_c != bias[c]:
                bias[c] = best_c
                best_f1 = best_c_f1
                improved = True
        if not improved:
            break

    return bias, best_m


# =============================================================================
#  K-fold cross-validation (leave-one-line-out)
# =============================================================================

def kfold_line_splits(lines):
    """Yield (held_out_line, other_lines) once per line -- leave-one-line-out."""
    lines = list(lines)
    for i, held in enumerate(lines):
        yield held, lines[:i] + lines[i + 1:]


def run_kfold_cv(lines, cfg, device, in_channels, out_dir, archs=None,
                 epochs=None, patience=None, verbose=True,
                 reuse_checkpoints=False, annot_dir=None, collect_oof=False,
                 training="early_stop", fixed_epochs=None, swa_epochs=0,
                 check_settings=True):
    """
    Leave-one-line-out cross-validation across every fully-annotated line, for
    each architecture in `archs` (defaults to cfg.archs).

    It answers "how well does this architecture generalize to a genuinely
    unseen line", with a real mean +/- std across folds -- far more honest
    than a single arbitrary line's score with few annotated lines. The fold
    models themselves are never deployed (each saw only len(lines)-1 lines):
    with final_training="all_lines" in train_segmentation.py they provide
    the out-of-fold predictions that tune the class bias and give every
    score (evaluate_out_of_fold), while the deployed model is trained
    separately on all lines (train_model_fixed + save_checkpoint).

    Trains len(archs) * len(lines) models from scratch -- expensive by
    construction. Pass epochs/patience to run cheaper folds than your main
    CFG.epochs/CFG.patience if the full setting would take too long len(lines)
    times over; None uses cfg.epochs/cfg.patience unchanged.

    Per-fold checkpoints are written to out_dir/kfold_checkpoints/. They are
    not meant for real inference -- each one only ever saw len(lines)-1 lines
    -- but they ARE what evaluate_out_of_fold() uses: each one predicting the
    line it never saw.

    reuse_checkpoints=True loads a fold's saved model instead of training it
    again, unless an annotation was edited after it was saved (annot_dir is
    needed to check that) or it was trained with different settings
    (fold_settings, saved in each fold file). check_settings=False skips the
    settings check -- only for reading a folder known to hold one consistent
    run, e.g. one experiment's output folder.

    training="early_stop": each fold trains up to `epochs` and keeps the epoch
    that scored best ON ITS HELD-OUT LINE -- so that line's score is slightly
    optimistic (the epoch was picked on it). training="fixed": each fold
    trains exactly like the final all-lines model (train_model_fixed,
    fixed_epochs, weights of the last swa_epochs averaged), never looking at
    its held-out line -- the held-out scores then estimate that recipe
    without any selection on the test line.

    Training data comes from make_train_loader (patch sizes, contact ignore
    band); validation patches are cfg.patch, the size prediction uses.

    collect_oof=True also keeps every fold's logits on its held-out line
    (painted pixels only, float16), for tuning the class bias on all lines
    pooled (tune_bias_from_logits).

    Returns {arch: {"folds": [...], "mean_minority_f1", "std_minority_f1",
    "mean_per_class_f1", "std_per_class_f1", "n_folds_per_class",
    "oof_logits", "oof_true"}}. Per-class means skip folds where that class
    isn't painted on the held-out line.
    """
    archs = archs or cfg.archs
    lines = list(lines)
    if len(lines) < 2:
        raise ValueError(f"k-fold needs at least 2 fully-annotated lines, got {len(lines)}.")
    if len(lines) < 4 and verbose:
        print(f"NOTE: only {len(lines)} lines -- with this few folds, mean/std below is a "
              f"rough estimate, not a precise one. Still far more honest than trusting a "
              f"single split.")

    if training not in ("early_stop", "fixed"):
        raise ValueError(f"training must be 'early_stop' or 'fixed', got {training!r}")
    if training == "fixed" and not fixed_epochs:
        raise ValueError("training='fixed' needs fixed_epochs")
    fold_cfg = copy.copy(cfg)
    fold_cfg.epochs = epochs or cfg.epochs
    fold_cfg.patience = patience or cfg.patience

    ckpt_dir = os.path.join(out_dir, "kfold_checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    results = {a: {"folds": [], "oof_logits": [], "oof_true": []} for a in archs}
    n_folds = len(lines)

    for fi, (held, others) in enumerate(kfold_line_splits(lines), start=1):
        if verbose:
            print(f"\n{'#' * 70}\nFOLD {fi}/{n_folds}: held out {held.name}\n{'#' * 70}")

        train_loader, train_ds = make_train_loader(others, cfg, device)
        val_ds = SegmentationPatchDataset([held], patch=cfg.patch, stride=cfg.patch,
                                       pos_oversample=1, augment=False, exclusive=True)
        if len(train_ds) == 0 or len(val_ds) == 0:
            if verbose:
                print(f"  SKIPPING fold: empty dataset (train={len(train_ds)}, "
                      f"val={len(val_ds)}). Lower min_label_frac or check {held.name} "
                      f"has enough painted pixels.")
            continue

        nw = getattr(cfg, "num_workers", 0)
        val_loader = DataLoader(val_ds, batch_size=batch_size_for(cfg, cfg.patch), shuffle=False,
                                num_workers=nw, pin_memory=(device.type == "cuda"),
                                persistent_workers=(nw > 0))

        try:
            class_weights, _ = compute_class_weights(others)
        except ValueError as e:
            if verbose:
                print(f"  SKIPPING fold: {e}")
            continue

        for arch in archs:
            model = build_model(arch, cfg.encoder, N_CLASSES, device, in_channels=in_channels,
                                decoder_dropout=getattr(cfg, "decoder_dropout", 0.0))
            ckpt_path = kfold_checkpoint_path(out_dir, arch, held.name)
            settings = fold_settings(cfg, in_channels, training, fold_cfg.epochs,
                                     fold_cfg.patience, fixed_epochs, swa_epochs)
            why_not = (_kfold_reuse_problem(ckpt_path, lines, annot_dir,
                                            settings if check_settings else None)
                       if reuse_checkpoints else "reuse off")
            if why_not is None:
                model.load_state_dict(torch.load(ckpt_path, map_location=device,
                                                 weights_only=False)["model"])
                if verbose:
                    print(f"  [{arch}] reusing saved fold model {os.path.basename(ckpt_path)}")
            else:
                if reuse_checkpoints and verbose:
                    print(f"  [{arch}] can't reuse the saved fold model ({why_not}) -- training it.")
                criterion = ComboLoss(class_weights, dice_weight=cfg.dice_weight, device=device)
                if training == "fixed":
                    model, _ = train_model_fixed(model, train_loader, criterion, cfg, device,
                                                 fixed_epochs, swa_epochs, ckpt_path)
                else:
                    model, _ = train_model(model, train_loader, val_loader, criterion, fold_cfg,
                                           device, ckpt_path, n_classes=N_CLASSES)
                # Record how this fold model was trained, for the reuse check.
                saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                saved["settings"] = settings
                torch.save(saved, ckpt_path)

            logits_v, true_v = _collect_logits(model, val_loader, device, N_CLASSES)
            bias, m = tune_bias_from_logits(logits_v, true_v, N_CLASSES)
            results[arch]["folds"].append({"held_out": held.name, "metrics": m, "bias": bias,
                                           "ckpt": ckpt_path})
            if collect_oof:
                # This fold's model on the one line it never trained on. Pooled
                # across folds, these are out-of-fold predictions for every line.
                keep = true_v != IGNORE_INDEX
                results[arch]["oof_logits"].append(logits_v[keep].astype(np.float16))
                results[arch]["oof_true"].append(true_v[keep].astype(np.uint8))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if verbose:
                # "-" = class not painted on the held-out line (no F1 there;
                # it is also left out of minority F1 and the k-fold means).
                def _f(k):
                    return f"{m['f1'][k]:.4f}" if m["present"][k] else "- (not painted)"
                per_class = ", ".join(f"{CLASS_NAMES[k]} {_f(k)}" for k in MINORITY_CLASSES)
                print(f"  [{arch}] held out {held.name}: minority F1 {m['minority_f1']:.4f} "
                      f"| {CLASS_NAMES[TARGET_CLASS]} F1 {_f(TARGET_CLASS)}  "
                      f"({per_class})")

    for arch in archs:
        folds = results[arch]["folds"]
        f1s = np.array([f["metrics"]["minority_f1"] for f in folds])
        # A class not painted on a held-out line has no F1 there (it would be
        # 0 whatever the model does), so that fold is left out of the class's
        # mean/std instead of dragging it down.
        per_class = np.array([np.where(f["metrics"]["present"], f["metrics"]["f1"], np.nan)
                              for f in folds])
        results[arch]["mean_minority_f1"] = float(f1s.mean()) if len(f1s) else float("nan")
        results[arch]["std_minority_f1"] = float(f1s.std()) if len(f1s) else float("nan")
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            results[arch]["mean_per_class_f1"] = np.nanmean(per_class, axis=0) if len(per_class) else None
            results[arch]["std_per_class_f1"] = np.nanstd(per_class, axis=0) if len(per_class) else None
        results[arch]["n_folds_per_class"] = ((~np.isnan(per_class)).sum(axis=0)
                                              if len(per_class) else None)

    return results


def kfold_checkpoint_path(out_dir, arch, held_name):
    """Where run_kfold_cv saves (and looks for) the fold model holding out `held_name`."""
    return os.path.join(out_dir, "kfold_checkpoints", f"{arch}__holdout_{held_name}.pt")


# Training settings that change what a fold model learns, on top of the
# preprocessing ones in CFG_SNAPSHOT_KEYS. Speed-only settings (num_workers,
# prefetch, cudnn_benchmark, infer_batch_size...) are left out on purpose.
FOLD_TRAINING_KEYS = [
    "train_patch_sizes", "stride_train", "min_label_frac", "pos_oversample",
    "augment_rotation_deg", "augment_gain_range", "augment_gain_log",
    "boundary_ignore_px", "boundary_ignore_pairs",
    "batch_size", "lr_encoder", "lr_decoder", "weight_decay", "dice_weight", "amp",
]


def fold_settings(cfg, in_channels, training, epochs, patience, fixed_epochs, swa_epochs):
    """
    Everything that defines how a k-fold model was trained, as plain JSON
    types: the preprocessing snapshot, the training settings, the k-fold
    mode and epochs, the input channels and the class names. Saved in each
    fold checkpoint; a saved fold model is only reused if this matches.
    """
    s = snapshot_cfg(cfg)
    s.update({k: getattr(cfg, k) for k in FOLD_TRAINING_KEYS if hasattr(cfg, k)})
    s.update(kfold_training=training, in_channels=int(in_channels), class_names=list(CLASS_NAMES))
    if training == "fixed":
        s.update(fixed_epochs=fixed_epochs, swa_epochs=swa_epochs)
    else:
        s.update(epochs=epochs, patience=patience)
    return json.loads(json.dumps(s, default=str))   # tuples -> lists, as when read back


def _kfold_reuse_problem(ckpt_path, lines, annot_dir, settings=None):
    """
    None if a saved fold model can be reused, otherwise the reason it can't.
    A fold model is stale once any line's annotation was saved after it: the
    model was trained (and is scored) on paint that no longer exists.

    settings (from fold_settings): also stale if the saved model was trained
    with different settings, or records none (saved before this check
    existed). settings=None skips that check -- only for reading fold models
    whose folder is known to hold one consistent run.
    """
    if not os.path.exists(ckpt_path):
        return "no saved file"
    if annot_dir is None:
        return "annot_dir not given, can't check the annotations are unchanged"
    t_ckpt = os.path.getmtime(ckpt_path)
    for ln in lines:
        p = annotation_path(annot_dir, ln)
        if os.path.exists(p) and os.path.getmtime(p) > t_ckpt:
            return f"{os.path.basename(p)} was edited after it was saved"
    if settings is not None:
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False).get("settings")
        if saved is None:
            return "it records no training settings (saved before they were recorded)"
        diff = sorted(k for k in set(saved) | set(settings) if saved.get(k) != settings.get(k))
        if diff:
            return "trained with different settings: " + ", ".join(diff)
    return None


# =============================================================================
#  Out-of-fold evaluation: every annotated line predicted by the k-fold model
#  that never saw it -- a score over ALL lines, none of it training data.
# =============================================================================

def _disk(radius):
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (yy ** 2 + xx ** 2) <= r * r


def tolerance_counts(pred, true, cls, tol):
    """
    Counts for a boundary-tolerant F1 of one class on one section:
    [predicted pixels within `tol` px of a painted one, predicted pixels,
     painted pixels within `tol` px of a predicted one, painted pixels].
    Only painted pixels count as predictions (same as the strict score), and
    tol=0 gives exactly the strict precision and recall. Sum the counts over
    sections, then f1_from_tolerance_counts().

    Why: a thin class is a few pixels thick, so a thin body found
    in the right place but drawn one pixel off -- or one pixel wider than the
    brush stroke -- scores almost like a missed one in strict pixel F1. The
    tolerant score counts it as found.
    """
    labelled = true != IGNORE_INDEX
    pred_c = pred == cls
    p = pred_c & labelled
    t = true == cls
    if tol > 0:
        st = _disk(tol)
        t_near = ndi.binary_dilation(t, structure=st)
        p_near = ndi.binary_dilation(pred_c, structure=st)
    else:
        t_near, p_near = t, pred_c
    return np.array([(p & t_near).sum(), p.sum(), (t & p_near).sum(), t.sum()], dtype=np.int64)


def f1_from_tolerance_counts(c):
    """(precision, recall, f1) from summed tolerance_counts()."""
    prec = c[0] / max(c[1], 1)
    rec = c[2] / max(c[3], 1)
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)


def contact_error_counts(pred, true, cls, tol):
    """
    Where one class's errors happen, relative to its contacts with the other
    classes. For class `cls` on one section:
      fn / fp           missed painted pixels / wrongly predicted pixels
      fn_as[k]          what the missed pixels were predicted as instead
                        (index N_CLASSES = outside the evaluated area)
      fp_true[k]        what the wrongly predicted pixels really are
      fn_contact[k]     missed pixels within `tol` px of a painted contact
                        between `cls` and class k (both painted within tol)
      fp_contact[k]     same for wrongly predicted pixels
      fn_any_contact /  ... within `tol` px of a contact with ANY other class
      fp_any_contact
    A contact is hard to paint exactly, so if most errors sit on contacts,
    they are largely about where the boundary was drawn, not about missed or
    invented bodies. Sum the arrays over sections.
    """
    n = N_CLASSES
    st = _disk(tol)
    is_c = true == cls
    fn = is_c & (pred != cls)
    fp = (pred == cls) & ~is_c & (true != IGNORE_INDEX)
    near_c = ndi.binary_dilation(is_c, structure=st)
    pred_k = np.where(pred == IGNORE_INDEX, n, pred).astype(np.int64)
    out = dict(fn=int(fn.sum()), fp=int(fp.sum()),
               fn_as=np.bincount(pred_k[fn], minlength=n + 1)[:n + 1],
               fp_true=np.bincount(true[fp].astype(np.int64), minlength=n)[:n],
               fn_contact=np.zeros(n, np.int64), fp_contact=np.zeros(n, np.int64))
    any_zone = np.zeros_like(is_c)
    for k in range(n):
        if k == cls:
            continue
        zone = near_c & ndi.binary_dilation(true == k, structure=st)
        out["fn_contact"][k] = int((fn & zone).sum())
        out["fp_contact"][k] = int((fp & zone).sum())
        any_zone |= zone
    out["fn_any_contact"] = int((fn & any_zone).sum())
    out["fp_any_contact"] = int((fp & any_zone).sum())
    return out


def _add_counts(acc, new):
    if acc is None:
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in new.items()}
    for k, v in new.items():
        acc[k] = acc[k] + v
    return acc


def evaluate_out_of_fold(lines, kfold_results, cfg, device, in_channels, archs=None, tol=2,
                         focus_class=None, fp16=True, nested_bias=True, despeckle=False,
                         verbose=True):
    """
    Score each architecture on EVERY annotated line, each line predicted by
    the k-fold model that held it out (out-of-fold), the way prediction does
    it: full-line sliding window, the class bias (and despeckling only if
    despeckle=True; by default the raw argmax is scored). Needs
    run_kfold_cv(..., collect_oof=True) results.

    The class bias is tuned once per architecture on all folds' held-out
    logits pooled (tune_bias_from_logits) -- every painted line, none of it
    seen by the model that predicted it. That bias is the one to save with
    the final model trained on all lines: tuning it on a single hold-out line
    would mean either holding back training data or, as happened with a line
    that has no paint of a class, tuning a class on a line where it doesn't
    occur.

    nested_bias=True (for reporting): each line is scored with a bias tuned
    on the OTHER lines' out-of-fold logits only, so nothing about a line --
    neither the model nor the bias -- was fitted on it. The bias returned for
    the final model is still the one tuned on all lines.

    Uses one deterministic pass (no MC dropout) for speed; prediction
    averages several dropout passes, which differs little.

    Also returns "fold_minority_f1" (one per line, from that line's own
    confusion matrix) and its mean/std: the k-fold score with the bias
    nested.

    Returns {arch: {"bias", "cm", "metrics", "tol" {class: (P, R, F1)},
    "contact" (contact_error_counts for focus_class, summed), "per_line"
    [...], "preds" {line name: class map}}}.
    """
    archs = archs or list(kfold_results)
    focus = TARGET_CLASS if focus_class is None else focus_class
    by_name = {ln.name: ln for ln in lines}
    mop = default_min_object_pixels(cfg)
    out = {}
    for arch in archs:
        r = kfold_results[arch]
        if not r.get("oof_logits"):
            raise ValueError(f"{arch}: no out-of-fold logits -- run run_kfold_cv with "
                             f"collect_oof=True.")
        t0 = time.time()
        bias, _ = tune_bias_from_logits(np.concatenate(r["oof_logits"]),
                                        np.concatenate(r["oof_true"]), N_CLASSES)
        n_f = len(r["folds"])
        fold_bias = [bias] * n_f
        if nested_bias and n_f > 1:
            fold_bias = [tune_bias_from_logits(
                             np.concatenate([r["oof_logits"][j] for j in range(n_f) if j != i]),
                             np.concatenate([r["oof_true"][j] for j in range(n_f) if j != i]),
                             N_CLASSES)[0] for i in range(n_f)]
        fold_f1 = []
        cm = np.zeros((N_CLASSES, N_CLASSES), np.int64)
        tolc = {c: np.zeros(4, np.int64) for c in MINORITY_CLASSES}
        contact, per_line, preds = None, [], {}
        n_outside = 0
        for fi, fold in enumerate(r["folds"]):
            ln = by_name[fold["held_out"]]
            model = build_model(arch, cfg.encoder, N_CLASSES, device, in_channels=in_channels,
                                decoder_dropout=getattr(cfg, "decoder_dropout", 0.0))
            model.load_state_dict(torch.load(fold["ckpt"], map_location=device,
                                             weights_only=False)["model"])
            prob, pred, _ = predict_line(model, ln, cfg.patch, cfg.stride_infer, device,
                                         N_CLASSES, class_bias=fold_bias[fi], mc_samples=1,
                                         infer_batch_size=getattr(cfg, "infer_batch_size", 32),
                                         fp16=fp16)
            del model
            if despeckle:
                pred = clean_prediction(pred, prob, mop, classes=list(mop.keys()))
            true = ln.labels()
            # Painted pixels outside the evaluated area (no-data mask) get no
            # prediction at all, here or in the real prediction; leave them out.
            outside = (pred == IGNORE_INDEX) & (true != IGNORE_INDEX)
            n_outside += int(outside.sum())
            if outside.any():
                true = true.copy()
                true[outside] = IGNORE_INDEX
            cm_l = confusion_matrix(pred, true, N_CLASSES)
            cm += cm_l
            m_l = metrics_from_cm(cm_l)
            fold_f1.append(m_l["minority_f1"])
            row = {"line": ln.name, "strict": {}, "tol": {}, "minority_f1": m_l["minority_f1"]}
            for c in MINORITY_CLASSES:
                tc = tolerance_counts(pred, true, c, tol)
                tolc[c] += tc
                if m_l["present"][c]:
                    row["strict"][c] = float(m_l["f1"][c])
                    row["tol"][c] = f1_from_tolerance_counts(tc)[2]
            per_line.append(row)
            contact = _add_counts(contact, contact_error_counts(pred, true, focus, tol))
            preds[ln.name] = pred
        if device.type == "cuda":
            torch.cuda.empty_cache()
        out[arch] = dict(bias=bias, cm=cm, metrics=metrics_from_cm(cm),
                         tol={c: f1_from_tolerance_counts(v) for c, v in tolc.items()},
                         contact=contact, per_line=per_line, preds=preds, tol_px=tol,
                         focus_class=focus, n_painted_outside=n_outside,
                         nested_bias=bool(nested_bias and n_f > 1), fold_bias=fold_bias,
                         fold_minority_f1=fold_f1,
                         mean_fold_minority_f1=float(np.mean(fold_f1)),
                         std_fold_minority_f1=float(np.std(fold_f1)))
        if verbose:
            print(f"  [{arch}] out-of-fold evaluation of {len(per_line)} lines: "
                  f"{time.time() - t0:.0f} s"
                  + (f"  ({n_outside:,} painted pixels in no-data zones, not scored)"
                     if n_outside else ""))
    return out


# =============================================================================
#  Inference
# =============================================================================

def _gaussian_window(p, sigma_scale=0.125):
    ax = np.arange(p) - (p - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2 * (p * sigma_scale) ** 2))
    w = np.outer(g, g)
    return (w / w.max() + 1e-3).astype(np.float32)


def enable_dropout(model):
    """Switch every dropout layer (Dropout, Dropout2d, ...) back on for MC sampling."""
    for m in model.modules():
        if isinstance(m, nn.modules.dropout._DropoutNd):
            m.train()


@torch.no_grad()
def predict_line(model, line, patch, stride, device, n_classes=None,
                 class_bias=None, mc_samples=1, mask_to_roi=True, infer_batch_size=32,
                 fp16=False, mc_dropout=None):
    """
    Sliding-window inference with Gaussian blending, optionally averaged over
    several MC-dropout passes for an epistemic-uncertainty estimate.

    Tiling is not an optimization here, it is a correctness requirement.
    DeepLabv3+'s ASPP averages over the whole feature map and BatchNorm
    statistics were estimated on patch-sized inputs, so a full-section forward
    pass gives the network global context it never saw in training.

    infer_batch_size IS a real optimization, unlike tiling: tiles are batched
    through the model infer_batch_size at a time instead of one at a time.
    Purely a hardware/speed knob -- batching a forward pass doesn't change
    its output, so this has no effect on predictions and deliberately isn't
    part of a checkpoint's own recorded settings. Raise it if you have GPU
    memory headroom to spare, lower it on an out-of-memory error.

    The Gaussian-window blending itself is also vectorized: rather than a
    Python loop adding each tile's weighted probability into the accumulator
    one at a time (a real bottleneck once infer_batch_size stopped being the
    limiting factor -- observed directly as GPU utilization dropping well
    below 100% at large batch sizes, with VRAM still mostly unused), every
    tile's target pixels are precomputed ONCE as flat spatial indices
    (built straight from the same tiling positions used above, not relying
    on any other function's internal ordering assumptions), and blending
    becomes a single index_add_ call per MC sample instead of one add per
    tile. Validated against the original per-tile loop with a synthetic
    reference before this replaced it -- exact match across standard,
    irregular-dimension, multi-MC-sample, and heavy-tile-overlap cases.

    Uses line.context (2.5D stack) automatically if it's set, otherwise falls
    back to the single amplitude channel -- no separate code path needed for
    2.5D vs. 1-channel inference.

    class_bias, if given, is added to the logits before softmax on every
    tile -- this is where the bias from tune_class_bias gets applied.

    Returns
    -------
    mean_prob : (n_classes, H, W) float32, blended class probabilities
    pred      : (H, W) uint8, argmax over mean_prob
    unc       : (H, W) float32, std of the winning class's probability across
                MC passes (0 everywhere if mc_samples == 1)

    n_classes=None takes the configured scheme's count. Pass it explicitly
    when running a CHECKPOINT whose own scheme may differ from the currently
    configured one -- the model's output width is fixed by its weights, not
    by whatever scheme happens to be configured now.

    fp16=True runs the network in mixed precision (CUDA only; ignored on
    CPU). Measured 1.4x faster on this project's U-Net with differences no
    larger than run-to-run MC-dropout noise. Logits are converted back to
    float32 before the bias, softmax and blending.
    """
    n_classes = resolve_n_classes(n_classes)
    use_fp16 = bool(fp16) and device.type == "cuda"
    model.eval()
    # Dropout is on for MC averaging (mc_samples > 1), or when asked for
    # explicitly: mc_dropout=True makes even a single pass a dropout sample
    # (multi-direction prediction averages such passes across directions).
    if mc_samples > 1 or mc_dropout:
        enable_dropout(model)

    bias = torch.zeros(n_classes, device=device) if class_bias is None \
        else torch.as_tensor(class_bias, dtype=torch.float32, device=device)

    # (C, H, W): the 2.5D stack if present, otherwise the single amplitude
    # channel promoted to a length-1 channel axis so the rest of this
    # function doesn't need to branch on 2.5D vs. not.
    seis = line.context if line.context is not None else line.seismic[None, ...]
    c_in, h, w = seis.shape
    pad_h = max(0, patch - h) + (-(h - patch) % stride if h > patch else 0)
    pad_w = max(0, patch - w) + (-(w - patch) % stride if w > patch else 0)
    padded = np.pad(seis, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, ph, pw = padded.shape

    window = torch.from_numpy(_gaussian_window(patch)).to(device)
    tensor = torch.from_numpy(padded).float().to(device)

    positions = [(r, c) for r in range(0, ph - patch + 1, stride)
                        for c in range(0, pw - patch + 1, stride)]
    n_tiles = len(positions)

    # Extract every tile once into a single (n_tiles, C, patch, patch) batch,
    # so the model processes infer_batch_size tiles per forward call instead
    # of one at a time.
    tiles = torch.empty((n_tiles, c_in, patch, patch), device=device)
    for i, (r, c) in enumerate(positions):
        tiles[i] = tensor[:, r:r + patch, c:c + patch]

    # Precompute, ONCE (geometry doesn't change across MC samples), the flat
    # spatial index every tile pixel scatters into in the (ph, pw) padded
    # image -- built directly from `positions`, the same list used above.
    dy, dx = torch.meshgrid(torch.arange(patch, device=device),
                            torch.arange(patch, device=device), indexing="ij")
    local_flat = (dy * pw + dx).reshape(-1)                                # (patch*patch,)
    tile_r = torch.tensor([r for r, c in positions], device=device)
    tile_c = torch.tensor([c for r, c in positions], device=device)
    tile_base = (tile_r * pw + tile_c).view(-1, 1)                         # (n_tiles, 1)
    flat_idx = (tile_base + local_flat.view(1, -1)).reshape(-1)            # (n_tiles*patch*patch,)

    acc = torch.zeros((mc_samples, n_classes, ph, pw), device=device)
    for s in range(mc_samples):
        prob_chunks = []
        for start in range(0, n_tiles, infer_batch_size):
            end = min(start + infer_batch_size, n_tiles)
            batch = _to_layout(tiles[start:end])                          # (B, C, patch, patch)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits = model(batch)
            logits = logits.float() + bias[None, :, None, None]
            prob_chunks.append(torch.softmax(logits, dim=1))
        probs_all = torch.cat(prob_chunks, dim=0)                         # (n_tiles, n_classes, patch, patch)
        weighted = probs_all * window[None, None, :, :]
        weighted_flat = weighted.permute(1, 0, 2, 3).reshape(n_classes, -1)  # (n_classes, n_tiles*patch*patch)

        acc_s_flat = torch.zeros(n_classes, ph * pw, device=device)
        acc_s_flat.index_add_(1, flat_idx, weighted_flat)
        acc[s] = acc_s_flat.view(n_classes, ph, pw)

    window_flat = window.reshape(-1)
    norm_source = window_flat.unsqueeze(0).expand(n_tiles, -1).reshape(-1)   # (n_tiles*patch*patch,)
    norm_flat = torch.zeros(ph * pw, device=device)
    norm_flat.index_add_(0, flat_idx, norm_source)
    norm = norm_flat.view(1, 1, ph, pw)

    acc = (acc / norm.clamp_min(1e-8))[:, :, :h, :w]
    mean_prob = acc.mean(0)
    pred = mean_prob.argmax(0)
    winning_prob = torch.gather(acc, 1, pred.expand(mc_samples, 1, h, w))[:, 0]
    unc = winning_prob.std(0).cpu().numpy().astype(np.float32) if mc_samples > 1 \
        else np.zeros((h, w), dtype=np.float32)

    mean_prob = mean_prob.cpu().numpy().astype(np.float32)
    pred = pred.cpu().numpy().astype(np.uint8)

    if mask_to_roi:
        mean_prob[:, ~line.roi_mask] = 0.0
        pred[~line.roi_mask] = IGNORE_INDEX
        unc[~line.roi_mask] = 0.0

    model.eval()
    return mean_prob, pred, unc


def remove_small_objects(binary, min_size):
    """Drop connected components smaller than min_size pixels."""
    if min_size <= 1:
        return binary
    lab, n = ndi.label(binary)
    if n == 0:
        return binary
    sizes = np.bincount(lab.ravel())
    keep = np.zeros(sizes.shape, dtype=bool)
    keep[sizes >= min_size] = True
    keep[0] = False
    return keep[lab]


# =============================================================================
#  MULTI-DIRECTION PREDICTION (vertical sections at several azimuths)
#
#  A model trained on inline and crossline sections is applied to vertical
#  sections in N directions (every 180/N deg; 0 = inline, 90 = crossline).
#  For each direction the area is covered by parallel straight sections one
#  bin apart, anchored on the survey grid (so 0 and 90 deg are exactly the
#  inlines and crosslines). A section's traces are bilinearly interpolated
#  from the 4 nearest real traces; its 2.5D context is the parallel sections
#  of the same direction at the model's neighbour spacing. Each section's
#  class probabilities are spread back onto the grid with the same bilinear
#  weights, and the directions are averaged per voxel (mean). Assumes square
#  bins (rotated sections are then sampled evenly in every direction).
# =============================================================================
def direction_angles(n_directions):
    """[0, 180/n, 2*180/n, ...] degrees; 0 = inline sections, 90 = crossline."""
    return [k * 180.0 / n_directions for k in range(n_directions)]


def section_frame(angle_deg):
    """
    Unit vectors in grid-index units (i = inline index, j = crossline index):
    e along the section, n towards the next parallel section. 0 deg gives
    inline sections (traces along j, neighbours along i) and 90 deg crossline
    sections, each with the 2.5D channel order the model was trained with.
    Inline and crossline sections have opposite handedness in training, so
    angles nearer 90 deg use the crossline one and the rest the inline one.
    """
    th = np.radians(angle_deg)
    e = np.array([np.sin(th), np.cos(th)])
    h = -1.0 if 45 < (angle_deg % 180) < 135 else 1.0
    n = h * np.array([np.cos(th), -np.sin(th)])
    return np.round(e, 12), np.round(n, 12)


def grid_sections(angle_deg, block_origin, block_shape, target_origin, target_shape):
    """
    Sections of one direction through a loaded block of traces. The sections
    are the lines t * n + s * e (t, s integers) through survey grid node
    (0, 0), clipped to the block [block_origin, block_origin + block_shape)
    and kept if they pass within one trace of the target area. Returns n and
    a list of (W, 2) arrays of block-local fractional grid points.
    """
    e, n = section_frame(angle_deg)
    b0 = np.asarray(block_origin, dtype=np.float64)
    nI, nJ = block_shape
    corners = b0[None] + np.array([[0, 0], [nI - 1, 0], [0, nJ - 1], [nI - 1, nJ - 1]], float)
    tn, se = corners @ n, corners @ e
    s = np.arange(np.floor(se.min()) - 1, np.ceil(se.max()) + 2)
    lo = np.asarray(target_origin, dtype=np.float64) - b0
    hi = lo + np.asarray(target_shape, dtype=np.float64)
    out = []
    for t in range(int(np.floor(tn.min())) - 1, int(np.ceil(tn.max())) + 2):
        p = t * n[None] + s[:, None] * e[None] - b0[None]
        r = np.round(p)
        p = np.where(np.abs(p - r) < 1e-6, r, p)
        ok = (p[:, 0] >= 0) & (p[:, 0] <= nI - 1) & (p[:, 1] >= 0) & (p[:, 1] <= nJ - 1)
        if ok.sum() < 2:
            continue
        p = p[ok]
        if np.any(np.all((p > lo - 1) & (p < hi), axis=1)):
            out.append(p)
    return n, out


def gather_traces_bilinear(V, p):
    """Traces (W, H) at fractional block points p (W, 2) from a block V (nI, nJ, H)."""
    nI, nJ = V.shape[:2]
    pi = np.clip(p[:, 0], 0, nI - 1)
    pj = np.clip(p[:, 1], 0, nJ - 1)
    i0 = np.floor(pi).astype(np.int64)
    j0 = np.floor(pj).astype(np.int64)
    fi, fj = pi - i0, pj - j0
    i1, j1 = np.minimum(i0 + 1, nI - 1), np.minimum(j0 + 1, nJ - 1)
    out = (((1 - fi) * (1 - fj))[:, None] * V[i0, j0] + (fi * (1 - fj))[:, None] * V[i1, j0]
           + ((1 - fi) * fj)[:, None] * V[i0, j1] + (fi * fj)[:, None] * V[i1, j1])
    return out.astype(np.float32)


def splat_section_probs(acc, wsum, q, prob, roi):
    """
    Add one section's probabilities onto the grid with bilinear weights.
    acc (nI, nJ, C, H) and wsum (nI, nJ, H) are the target accumulators, q
    (W, 2) the section's points in target-grid coordinates, prob (C, H, W),
    roi (H, W) bool (no-data pixels get no weight). wsum=None leaves the
    weights alone (several passes of one section share one weight sum).

    Points two apart along a straight section are >= sqrt(2) grid units apart
    along its dominant axis, so within each parity class every point lands on
    a different node for each of the 4 corners: plain fancy-index += is then
    exact, and much faster than np.add.at.
    """
    nI, nJ = acc.shape[:2]
    i0 = np.floor(q[:, 0]).astype(np.int64)
    j0 = np.floor(q[:, 1]).astype(np.int64)
    fi, fj = q[:, 0] - i0, q[:, 1] - j0
    pt = prob.transpose(2, 0, 1)                      # (W, C, H)
    rt = roi.T.astype(np.float32)                     # (W, H)
    for par in (0, 1):
        sel = np.arange(par, len(q), 2)
        for di, dj, w in ((0, 0, (1 - fi) * (1 - fj)), (1, 0, fi * (1 - fj)),
                          (0, 1, (1 - fi) * fj), (1, 1, fi * fj)):
            a, b, ws = i0[sel] + di, j0[sel] + dj, w[sel]
            ok = (ws > 1e-9) & (a >= 0) & (a < nI) & (b >= 0) & (b < nJ)
            if not ok.any():
                continue
            k = sel[ok]
            wr = ws[ok, None] * rt[k]                 # (n, H)
            if wsum is not None:
                wsum[a[ok], b[ok]] += wr
            acc[a[ok], b[ok]] += pt[k] * wr[:, None, :]


def _ordered_parallel(items, fn, workers, depth):
    """Yield (item, fn(item)) in order, with up to `depth` items being built
    ahead by `workers` threads (numpy releases the GIL in the heavy parts)."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    it = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending = deque()
        for x in it:
            pending.append((x, ex.submit(fn, x)))
            if len(pending) >= depth:
                break
        while pending:
            x, fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append((nxt, ex.submit(fn, nxt)))
            yield x, fut.result()


def predict_multi_direction_tile(model, V, block_origin, target_origin, target_shape, angles, *,
                                 n_classes, class_bias, mc_samples, patch, stride, device,
                                 norm_stats, context_radius, context_step, z_start, sample_interval,
                                 trace_spacing, model_no_data=None, output_no_data=None,
                                 infer_batch_size=64, fp16=False, prefetch=2, post_workers=2,
                                 mc_dropout=True, separate_passes=False, build_workers=8,
                                 log=print):
    """
    Mean class probabilities over `angles` for one target area.

    V: block of raw traces (nI, nJ, H) loaded around the target, with
    block_origin its first (inline index, crossline index) in the survey.
    target_origin / target_shape: the area to predict, inside the block.
    context_step: {"inline": s_il, "crossline": s_xl} 2.5D neighbour spacing
    in grid steps (inline-like directions use s_il, crossline-like s_xl).
    model_no_data: config with the checkpoint's own no-data settings (as a
    line built from the volume gets them), output_no_data: the prediction
    run's override (apply_no_data_mask_override); either may be None.
    mc_dropout=True: every pass is an MC-dropout sample, also when
    mc_samples is 1 (16 directions x 1 pass), so every direction count
    averages the same kind of predictions.
    build_workers: threads building sections ahead of the GPU (bilinear
    traces, 2.5D channels, normalization, no-data mask); 1 = one background
    thread (prefetch_lines).
    separate_passes=True: each section is built once and predicted
    mc_samples times (one dropout pass each), and every pass is kept apart:
    returns a LIST of mc_samples means instead of one (for evaluations that
    share passes between settings; memory grows with mc_samples).

    Returns (mean, n_dir): mean (nTi, nTj, C, H) float32, NaN where no
    direction predicted; n_dir (nTi, nTj, H) uint8, the directions that did.
    """
    C = n_classes
    H = V.shape[2]
    center, scale, lim = norm_stats
    R = int(context_radius)
    nTi, nTj = target_shape
    oi = target_origin[0] - block_origin[0]
    oj = target_origin[1] - block_origin[1]
    n_out = mc_samples if separate_passes else 1
    S = [np.zeros((nTi, nTj, C, H), dtype=np.float32) for _ in range(n_out)]
    N = np.zeros((nTi, nTj, H), dtype=np.uint8)

    for angle in angles:
        t_az = time.time()
        nvec, sections = grid_sections(angle, block_origin, V.shape[:2], target_origin, target_shape)
        step = context_step["crossline" if 45 < (angle % 180) < 135 else "inline"]
        accs = [np.zeros((nTi, nTj, C, H), dtype=np.float32) for _ in range(n_out)]
        wsum = np.zeros((nTi, nTj, H), dtype=np.float32)

        def _build(k, angle=angle, nvec=nvec, step=step):
            p = sections[k]
            chans = [gather_traces_bilinear(V, p + o * step * nvec[None, :]).T for o in range(-R, R + 1)]
            raw = chans[R]
            stack = np.stack([apply_normalization(c_, center, scale, lim) for c_ in chans], 0)
            mask = (detect_no_data_mask(raw, verbose=False, **no_data_kwargs(model_no_data))
                    if model_no_data is not None and getattr(model_no_data, "mask_no_data_zones", False)
                    else None)
            ln = SeismicLine(name=f"az{angle:g}_{k}", path="<rotated section>", seismic=stack[R],
                             row_offset=0, n_samples_full=H, center=center, scale=scale,
                             sample_interval=sample_interval, trace_spacing=trace_spacing,
                             clip_limit=lim, context=stack if R > 0 else None, z_start=z_start,
                             no_data_mask=mask)
            if output_no_data is not None:
                apply_no_data_mask_override(ln, **no_data_kwargs(output_no_data))
            return ln

        def _splat(k, ln, probs):
            q = sections[k] - np.array([oi, oj], dtype=np.float64)
            for p_i, prob in enumerate(probs):
                splat_section_probs(accs[p_i], wsum if p_i == 0 else None, q, prob, ln.roi_mask)

        with OrderedBackgroundWorker(post_workers) as post:
            source = (_ordered_parallel(range(len(sections)), _build, build_workers,
                                        max(2 * build_workers, prefetch))
                      if build_workers > 1 else prefetch_lines(range(len(sections)), _build, prefetch))
            for done, (k, ln) in enumerate(source):
                if separate_passes:
                    probs = [predict_line(model, ln, patch, stride, device, C, class_bias=class_bias,
                                          mc_samples=1, mask_to_roi=False,
                                          infer_batch_size=infer_batch_size, fp16=fp16,
                                          mc_dropout=True)[0] for _ in range(mc_samples)]
                else:
                    probs = [predict_line(model, ln, patch, stride, device, C, class_bias=class_bias,
                                          mc_samples=mc_samples, mask_to_roi=False,
                                          infer_batch_size=infer_batch_size, fp16=fp16,
                                          mc_dropout=mc_dropout)[0]]
                post.submit(_splat, k, ln, probs)
                if (done + 1) % 200 == 0:
                    el = time.time() - t_az
                    log(f"      {done + 1}/{len(sections)} sections, {el / 60:.1f} min, "
                        f"~{el / (done + 1) * (len(sections) - done - 1) / 60:.0f} min left")

        for a in range(nTi):                          # fold this direction into the mean
            w = wsum[a]
            valid = w > 1e-6
            for S_p, acc in zip(S, accs):
                S_p[a] += np.where(valid[:, None, :], acc[a] / np.maximum(w, 1e-8)[:, None, :], 0)
            N[a] += valid
        del accs, wsum
        log(f"    direction {angle:g} deg: {len(sections)} sections, {(time.time() - t_az) / 60:.1f} min")

    for a in range(nTi):
        n_ = N[a].astype(np.float32)
        for S_p in S:
            S_p[a] /= np.maximum(n_, 1)[:, None, :]
            S_p[a][np.broadcast_to((n_ == 0)[:, None, :], S_p[a].shape)] = np.nan
    return (S if separate_passes else S[0]), N


def multi_direction_tile_size(n_classes, n_samples, margin, ram_gb):
    """Largest square target tile (traces per side) whose accumulators and
    loaded block fit in ram_gb: 2 x float32 (C, H) per target trace (running
    sum + one direction), wsum/count, plus the float32 block with margin."""
    per_target = (8 * n_classes + 5) * n_samples
    per_block = 4 * n_samples
    budget = ram_gb * 1e9
    T = 16
    while (per_target * (T + 16) ** 2 + per_block * (T + 16 + 2 * margin) ** 2) <= budget:
        T += 16
    return T


def clean_prediction(pred, prob, min_object_pixels, classes=None):
    """
    Despeckle small connected components: pixels in a blob smaller than
    min_object_pixels are reassigned to whichever class had the SECOND-
    highest predicted probability AT THAT EXACT PIXEL -- the winning class,
    by definition, is the one being rejected as too small to trust, so the
    model's own next-best guess there is a more grounded fallback than a
    fixed lookup table applied everywhere regardless of context.

    Probability-based reassignment is what makes this class-scheme-agnostic.
    A fixed "class A despeckles to class B" table would need an entry for
    every pair in the scheme, would have to be re-authored whenever the
    scheme changes, and would still be wrong wherever the local neighbour
    isn't the table's assumed one. Reading the model's own runner-up at that
    pixel needs no table at all and is locally correct by construction.

    prob: (n_classes, H, W) softmax probabilities from predict_line, the same
    array pred was computed from (pred = argmax(prob) per pixel).

    min_object_pixels: either a single int (applied uniformly to every class
    in `classes`) or a dict {class_index: int} for PER-CLASS thresholds. A
    dict matters once `classes` spans classes with very different natural
    scales: a genuinely real feature of one class can be tens of pixels
    while another class never legitimately appears below thousands, and one
    shared threshold cannot serve both without being far too aggressive for
    one or far too lenient for the other. Use suggest_min_object_pixels() to
    derive these from your own painted data. If a dict is given and a class
    in `classes` has no entry, that class is skipped (not despeckled).

    classes: which classes get despeckled at all -- defaults to the
    configured minority set. Pixels of any OTHER class are never touched
    here, regardless of blob size.
    """
    classes = resolve_minority(classes)
    out = pred.copy()
    for c in classes:
        if isinstance(min_object_pixels, dict):
            if c not in min_object_pixels:
                continue
            threshold = min_object_pixels[c]
        else:
            threshold = min_object_pixels
        mask = pred == c
        kept = remove_small_objects(mask, threshold)
        to_remove = mask & ~kept
        if not to_remove.any():
            continue
        prob_without_c = prob.copy()
        prob_without_c[c] = -np.inf   # the rejected class can never win again
        second_best = np.argmax(prob_without_c, axis=0)
        out[to_remove] = second_best[to_remove]
    return out


def default_min_object_pixels(cfg, minority=None):
    """
    Build the {class: threshold} dict clean_prediction expects, from CFG.

    Covers MINORITY classes only, all at CFG.min_object_pixels. Majority
    classes are deliberately never despeckled: they are, by definition, the
    classes with plenty of training signal and large contiguous extents, so a
    small-island rule there mostly removes real detail rather than noise.

    minority: the minority INDICES to use. Defaults to the configured
    scheme's. Pass a checkpoint's OWN minority set explicitly when applying a
    model whose scheme may differ from the one currently configured --
    indices only mean the same thing across schemes by coincidence, and
    despeckling the wrong class is a silent, plausible-looking corruption of
    the output rather than an error.

    cfg.min_object_pixels may itself be a dict {class_index: int} for
    per-class thresholds (see suggest_min_object_pixels); a scalar is applied
    to every minority class.
    """
    minority = resolve_minority(minority)
    mop = getattr(cfg, "min_object_pixels", 0)
    if isinstance(mop, dict):
        return {c: mop[c] for c in minority if c in mop}
    return {c: mop for c in minority}


def suggest_min_object_pixels(lines, classes=None, percentile=10.0,
                              min_plausible_size=None):
    """
    Suggests a PER-CLASS min_object_pixels threshold from the actual
    connected-component size distribution of PAINTED (ground-truth) labels
    across `lines` -- a data-driven starting point instead of one arbitrary
    number applied to every class.

    IMPORTANT CAVEAT, especially for the TARGET class: a small connected
    component in painted labels is NOT automatically noise. A target feature
    may be genuinely fragmented or thin in the data itself, and the
    interpreter may have deliberately painted something only a few pixels
    across because that is what is really there. A low percentile of PAINTED
    sizes is a reasonable proxy for "the smallest scale the interpreter
    tends to trust as real", but it is still a heuristic, not a hard
    boundary -- treat the returned numbers as a STARTING POINT to
    sanity-check against a few real lines, not an automatic replacement for
    judgment. Setting min_object_pixels too high for the target class risks
    despeckling away exactly the features the model exists to detect.

    min_plausible_size: if given, components SMALLER than this are dropped
    from the analysis entirely BEFORE computing statistics, and reported
    separately as "excluded" -- not silently. This is NOT the same idea as
    min_object_pixels itself (which decides what to do about small
    components in a PREDICTION); it's about not letting the diagnostic's
    own summary be dominated by ACCIDENTAL brush-stroke artifacts in your
    painted labels (a stray single-pixel mark from an imprecise click or
    an erase boundary), which would otherwise masquerade as "real tiny
    components" and badly distort percentiles. This failure mode is easy to
    hit in practice: a class painted almost entirely as large, confident
    bodies can still come out with a raw median of 1 pixel if enough stray
    clicks are in the data.

    A principled choice for this is CFG.brush_size: any deliberate touch of
    the paint brush, however brief, should rasterize to roughly that many
    connected pixels, so a component clearly smaller than the brush itself
    is more likely a rasterization/erase artifact than a deliberate stroke.
    This is a heuristic, not a certainty -- the excluded count is always
    printed so you can sanity-check it's a small, plausible fraction, not
    silently discarding a meaningful chunk of your real painted data.

    classes: defaults to the configured minority set.

    Returns {class_index: dict(suggested, min, p10, p25, median, max, n,
    n_excluded)} -- the full distribution, not just one number, so you can
    actually see what you'd be thresholding against before trusting it.
    """
    classes = resolve_minority(classes)
    sizes_by_class = {c: [] for c in classes}
    for ln in lines:
        labels = ln.labels()
        for c in classes:
            mask = labels == c
            if not mask.any():
                continue
            lab, n = ndi.label(mask)
            if n == 0:
                continue
            comp_sizes = np.bincount(lab.ravel())[1:]   # [0] is background, skip it
            sizes_by_class[c].extend(comp_sizes.tolist())

    report = {}
    for c in classes:
        sizes = np.array(sizes_by_class[c])
        if sizes.size == 0:
            print(f"  {CLASS_NAMES[c]}: no painted components found across these lines -- "
                 f"can't suggest a threshold.")
            continue
        n_total = len(sizes)
        n_excluded = 0
        if min_plausible_size is not None:
            keep = sizes >= min_plausible_size
            n_excluded = int((~keep).sum())
            sizes = sizes[keep]
            if sizes.size == 0:
                print(f"  {CLASS_NAMES[c]}: every one of {n_total} painted component(s) is "
                     f"smaller than min_plausible_size={min_plausible_size} -- nothing left "
                     f"to analyze. Check this class's painted data directly.")
                continue
        suggested = int(np.percentile(sizes, percentile))
        report[c] = dict(suggested=suggested, min=int(sizes.min()),
                         p10=int(np.percentile(sizes, 10)),
                         p25=int(np.percentile(sizes, 25)),
                         median=int(np.median(sizes)), max=int(sizes.max()),
                         n=len(sizes), n_excluded=n_excluded)
        excl_note = f"  ({n_excluded}/{n_total} excluded as < {min_plausible_size}px)" if n_excluded else ""
        print(f"  {CLASS_NAMES[c]:<20} n={report[c]['n']:>4d} components  "
             f"min={report[c]['min']:>5d}  p10={report[c]['p10']:>5d}  "
             f"p25={report[c]['p25']:>5d}  median={report[c]['median']:>6d}  "
             f"max={report[c]['max']:>7d}   suggested={suggested}{excl_note}")
    return report


def list_stray_components(lines, classes=None, min_plausible_size=4, max_report_per_class=20):
    """
    Locates individual painted components smaller than min_plausible_size
    (probable stray marks -- see suggest_min_object_pixels), one entry per
    component, with the exact (trace, sample) coordinate of its centroid so
    you can navigate straight to it and check directly.

    suggest_min_object_pixels only reports AGGREGATE statistics -- it can
    tell you that 340 of a class's 481 components are suspiciously small,
    but not WHERE any single one of them actually is. This is for finding
    and confirming (or correcting) each one, rather than trusting the
    aggregate count alone.

    Coordinates are raw array (row, col) positions within the line's own
    cropped window -- the same convention the paint_check_*.png "Trace
    (real trace numbers, matches napari)" x-axis already uses, so they
    should line up directly with what you see there and in napari. If
    CFG.vertical_exaggeration != 1 was used for annotation, napari's own
    on-screen sample readout may show a proportionally scaled value; the
    trace (column) coordinate is unaffected either way.

    classes: defaults to ALL configured classes if not given, deliberately
    NOT just the minority set -- a stray mark in a majority class is exactly
    what would otherwise go unnoticed, since clean_prediction never looks at
    those classes at all.

    max_report_per_class: caps how many get printed per class (sorted
    smallest/most-suspicious first), to avoid flooding the console if
    there are hundreds -- the full list is still in the returned value.
    """
    if classes is None:
        classes = list(range(N_CLASSES))
    found = []
    for ln in lines:
        labels = ln.labels()
        for c in classes:
            mask = labels == c
            if not mask.any():
                continue
            lab, n = ndi.label(mask)
            if n == 0:
                continue
            ids = np.arange(1, n + 1)
            sizes = ndi.sum(mask, lab, index=ids)
            small_ids = ids[sizes < min_plausible_size]
            if small_ids.size == 0:
                continue
            centroids = ndi.center_of_mass(mask, lab, index=small_ids)
            for comp_id, size, cen in zip(small_ids, sizes[sizes < min_plausible_size], centroids):
                row, col = cen
                found.append(dict(line=ln.name, class_index=c, class_name=CLASS_NAMES[c],
                                  size=int(size), sample=int(round(row)), trace=int(round(col))))

    found.sort(key=lambda r: r["size"])
    by_class = {}
    for r in found:
        by_class.setdefault(r["class_name"], []).append(r)

    for cname, items in by_class.items():
        print(f"{cname}: {len(items)} probable stray mark(s)")
        for r in items[:max_report_per_class]:
            print(f"    {r['line']:<45} trace={r['trace']:>5}  sample={r['sample']:>4}  "
                 f"size={r['size']}px")
        if len(items) > max_report_per_class:
            print(f"    ... and {len(items) - max_report_per_class} more (in the returned list)")
    return found


def to_full_section(arr, line, fill_value=0.0):
    """Place a cropped-window array back into full-section rows for SEG-Y export."""
    full = np.full((line.n_samples_full, arr.shape[1]), fill_value, dtype=np.float32)
    full[line.row_offset:line.row_offset + arr.shape[0], :] = arr
    return full


# =============================================================================
#  Amplitude baseline
# =============================================================================

def binary_metrics_from_values(values, is_positive, threshold):
    p = values >= threshold
    tp = int((p & is_positive).sum()); fp = int((p & ~is_positive).sum())
    fn = int((~p & is_positive).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(threshold=float(threshold), precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn)


def class_amplitude_baseline(lines, target_class, use="abs"):
    """
    Tuned |amplitude| threshold for one class vs. every other PAINTED class,
    over the whole ROI (no zone restriction -- painting can be anywhere now).

    This exists to be beaten. If "stronger reflections" is the whole story for
    a class, this simple detector captures it, and a CNN that does not clearly
    outperform it has learned nothing beyond what a colour bar already shows.
    """
    vals, pos = [], []
    for ln in lines:
        y = ln.labels()
        m = y != IGNORE_INDEX
        v = ln.seismic[m]
        vals.append(np.abs(v) if use == "abs" else v)
        pos.append(y[m] == target_class)
    vals = np.concatenate(vals)
    pos = np.concatenate(pos)
    if pos.sum() == 0:
        raise ValueError(f"No painted {CLASS_NAMES[target_class]} pixels in the given lines.")
    if pos.all():
        raise ValueError(f"Every painted pixel is {CLASS_NAMES[target_class]} -- "
                         f"paint at least one other class to compute a baseline.")

    qs = np.percentile(vals, np.linspace(50, 99.9, 60))
    sweep = [binary_metrics_from_values(vals, pos, t) for t in qs]
    best = max(sweep, key=lambda d: d["f1"])
    return best, sweep


# =============================================================================
#  Backward-compatible aliases.
#
#  These names are what the lithology-specific version of this library used.
#  They are kept so existing calling code keeps working, but new code should
#  use the generic names above -- nothing in this library is tied to
#  lithology any more.
# =============================================================================
LithologyPatchDataset = SegmentationPatchDataset
imshow_lith = imshow_classes
overlay_lith = overlay_classes
