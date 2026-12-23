# =============================================================================
#  predict_saved_model.py
#
#  Apply an already-trained model to new seismic -- NO training, NO napari,
#  NO annotation. This file contains no training code at all, so there is
#  nothing here that could accidentally retrain anything.
#
#  It loads one or more checkpoints saved by train_segmentation.py (its
#  Cell 6 writes segmentation_<arch>_final.pt, which bundles the model
#  weights, the tuned per-class bias, THE FULL CLASS SCHEME, and a snapshot
#  of every preprocessing setting the model was trained/validated with).
#  Because that snapshot is authoritative, you do NOT need to re-copy patch
#  size, clip_percentile, 2.5D settings, or the class definitions from the
#  training script by hand -- this script reads them straight out of the
#  checkpoint and applies them automatically. If you load two checkpoints
#  with different snapshots (e.g. one trained with use_25d=True and one
#  without), each is applied with ITS OWN settings, independently.
#
#  THE CLASS SCHEME COMES FROM THE CHECKPOINT, not from this file. Each
#  checkpoint knows its own class names, colours and minority flags, so its
#  output is always labelled and coloured the way it was trained -- even if
#  you load several checkpoints trained under different schemes at once.
#
#  What you DO need to set below: paths (where your new SEG-Y lives, where
#  the checkpoints are). Those are environment-specific, not something a
#  checkpoint can know.
#
#  All exported products are SEG-Y.
#
#  Run the whole file (F5), or step through cells with Ctrl+Enter.
#
#     Cell 0  config -- QUICK CONFIG at the top, advanced settings below
#     Cell 1  load checkpoints
#     Cell 2  predict on every SEG-Y in predict_dir, with every loaded model,
#             export SEG-Y + comparison figures
#     Cell 3  predict directly from a 3D volume, every Nth line (optional,
#             see CFG.predict_from_volume -- requires CFG.predict_line_range)
#     Cell 4  3D class + probability cube from one checkpoint (optional, see
#             CFG.build_probability_cube); predict_direction = "both"
#             combines inline and crossline predictions (CFG.both_combine),
#             "4dir" / "8dir" average sections in 4 / 8 directions
#
#  This is the ONLY script that predicts. train_segmentation.py just trains
#  and saves the checkpoints this one loads.
# =============================================================================

#%% [Cell 0] Configuration
import os
import sys
import glob
import gc
import time
from types import SimpleNamespace

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__ if "__file__" in dir() else ".")))
import seismic_seg_lib as L

# =============================================================================
#  ALL ON/OFF SWITCHES -- every True/False in this script, in one place.
#  Everything else (paths, numeric knobs) is further down in QUICK CONFIG /
#  ADVANCED CONFIG. Grouped by which cell each one gates.
# =============================================================================

# Three kinds of prediction, each 2D or 3D:
#   Cell 2  2D lines from the SEG-Y files in predict_dir    -> always runs
#   Cell 3  2D lines read out of the 3D volume, every Nth   -> predict_from_volume
#   Cell 4  a 3D cube (class + probability volumes)         -> build_probability_cube
# Cells 3 and 4 both use predict_line_range / predict_stride (further down).

# --- Cell 3: 2D lines taken from the 3D volume (INPUT side) ------------------
# Only about where the input lines come from, not about exporting.
# True = also predict individual lines read straight out of the 3D volume
# (every Nth line in predict_line_range, further down), so no per-line
# Petrel export is needed. Output: 2D sections (figures and, if export_segy,
# 2D SEG-Y), NOT a 3D cube -- the cube is Cell 4.
predict_from_volume = False

# --- figures ------------------------------------------------------------------
show_figures = True

# --- 2D SEG-Y export (OUTPUT of Cells 2 and 3 only) --------------------------
# True = write each predicted 2D line's class (and probability) section as
# a 2D SEG-Y into predictions_2d. False = figures and printed summaries only.
# Has no effect on 3D output: Cell 4's cubes are always written when
# build_probability_cube is True.
export_segy = False

# True = additionally detect and mask no-data regions in the OUTPUT of
# whatever's being predicted here, regardless of whether the loaded
# checkpoint's OWN training used mask_no_data_zones (m["cfg"] already
# governs that, for normalization -- this is separate and independent).
# Safe to turn on for ANY checkpoint, including one trained before this
# setting existed: it only affects what gets kept in the exported
# prediction (no-data pixels get -1 instead of a hallucinated class), never
# retroactively changes normalization, which must stay exactly what the
# model was actually trained on. Detects STRAIGHT rows/columns at the
# edges only, via row/column aggregate variance -- not per-pixel, not
# diagonal-capable, by deliberate choice; see
# train_segmentation.py Cell 0 for the full explanation.
mask_no_data_zones = True
no_data_threshold_ratio = 0.02
max_no_data_fraction = 0.6
# Extra rows/columns kept excluded beyond each detected edge run, as a
# safety buffer right at the boundary.
no_data_margin = 3
# Top edge trace by trace (water column above a dipping seafloor); see
# no_data_top in train_segmentation.py. Output masking only, like the rest
# of this block.
no_data_top = "trace"
no_data_top_threshold = 0.10

# --- Cell 4: full 3D cube (3D SEG-Y output) from ONE loaded checkpoint -------
# True = predict the lines in predict_line_range (step predict_stride) and
# write them as 3D SEG-Y cubes (class + the probabilities named below) into
# predictions_3d. Independent of predict_from_volume and export_segy, which
# are only about 2D lines.
build_probability_cube = True

# Which per-class probability cubes to write alongside the class cube, BY
# NAME. Names are resolved against THE CHECKPOINT'S OWN class names, so this
# keeps working regardless of what scheme the checkpoint was trained under;
# a name the checkpoint doesn't have is reported and skipped rather than
# silently mapped to the wrong channel. Empty list = class cube only.
prob_cube_class_names = ["Class 3"]

# Despeckle the class cube (every direction mode): minority-class objects
# smaller than the checkpoint's min_object_pixels are reassigned, section by
# section, to their second most likely class ("4dir" / "8dir" / "16dir":
# whole inlines, once every tile is done). A rule-based post-processing
# step, so False by default: the cube is then the model's argmax as is.
# When True, "_despeckled" is added to the cube file names.
despeckle_cube = False

# --- Cell 4 with predict_direction = "both" -----------------------------------
# Class whose inline-vs-crossline probability difference is written as an
# extra cube (|p_inline - p_xline|, 0 = both directions agree, 1 = one says
# certainly yes, the other certainly no; -1 = not evaluated).
disagreement_class_name = "Class 3"
# Write that disagreement cube? False = not written (and no scratch space
# used for it); the per-line comparison is still printed and drawn in the
# QC figures.
build_disagreement_cube = False
# How the two directions' class probabilities are combined at each pixel:
#   "mean"  average of inline and crossline (the original behaviour). A thin
#           feature seen by only one direction gets diluted and can be lost.
#   "max"   per class, the higher of the two probabilities, rescaled to sum
#           to 1, then argmax. The most confident direction wins, so a
#           thin body seen clearly by one direction survives.
# The mode is part of the output file names, so runs don't overwrite each other.
both_combine = "mean"
if both_combine not in ("mean", "max"):
    raise ValueError(f"both_combine must be 'mean' or 'max', got {both_combine!r}")
# Crosslines to predict for the averaging. None = every crossline in the
# volume. A smaller (start, end) range is a quick way to test "both" on a
# block: inside it pixels are averaged, outside it they stay inline-only.
both_xline_range = None
# MC-dropout passes per direction. None = half the checkpoint's mc_samples,
# rounded up (15 -> 8 per direction, 16 in total), so "both" costs about the
# same GPU time per line as the original single-direction run.
both_mc_samples_per_direction = None
# RAM (GB) used to hold one block of crossline results while the inlines
# are assembled. Larger = fewer, bigger reads from the scratch file.
both_ram_gb = 4.0
# Number of evenly spaced QC figures (seismic / inline only / averaged /
# disagreement) saved from the cube run.
both_qc_figures = 6

# --- Cell 4 with predict_direction = "4dir" / "8dir" --------------------------
# MC-dropout passes per direction. None = the checkpoint's mc_samples divided
# by the number of directions, rounded up (15 -> 4 for 4dir, 2 for 8dir, 1 for
# 16dir), so
# the GPU work per voxel stays about that of one single-direction run.
multi_mc_samples_per_direction = None
# RAM (GB) for one tile of the cube: the area is predicted tile by tile, each
# loaded with a margin of multi_margin traces so every section through it is
# long and has its full 2.5D context.
multi_ram_gb = 48.0
multi_margin = 160

# =============================================================================
#  QUICK CONFIG -- the things you'll actually change between runs.
#  Everything else lives in ADVANCED CONFIG below and is set-once-and-forget.
# =============================================================================

# Project folder: the folder this script is in (current folder if run without a file).
ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# Predict directly from a 3D volume -- see Cell 3. On/off switch
# (predict_from_volume) is in the toggle block above; these are its paths.
predict_volume_path = os.path.join(ROOT, "3D_Seismic", "survey.sgy")
# See train_segmentation.py Cell 0 for the full explanation --
# same fields, same behavior. Only change these if open_volume() raises
# "unable to find sorting".
iline_byte = 189
xline_byte = 193
# Which direction to predict in:
#   "inline"  inlines only (the original behaviour)
#   "xline"   crosslines only
#   "both"    inlines AND crosslines, combined pixel by pixel (see both_combine).
#             Applies to the probability cube (Cell 4) -- averaging needs a
#             crossline prediction under every trace of every inline, which
#             only a cube run produces. Cell 3 (QC lines) then predicts
#             inlines only. With build_disagreement_cube the cube also gets
#             a direction-disagreement volume, |p_inline - p_xline| for
#             disagreement_class_name.
#             predict_line_range / predict_stride then refer to INLINES.
#   "4dir"    vertical sections in 4 directions (0, 45, 90, 135 deg; 0 = inline)
#   "8dir"    vertical sections in 8 directions (every 22.5 deg)
#   "16dir"   vertical sections in 16 directions (every 11.25 deg)
#             For each direction the area is covered by parallel sections
#             one bin apart (traces interpolated from the 4 nearest real
#             traces; 2.5D context = the parallel neighbours), and the
#             directions' class probabilities are AVERAGED per voxel, then
#             argmax. Cube only (Cell 4); Cell 3 predicts inlines. The cube
#             covers the inlines in predict_line_range (written every
#             predict_stride-th) and the crosslines in both_xline_range
#             (None = all). Needs square bins.
predict_direction = "8dir"
if predict_direction not in ("inline", "xline", "both", "4dir", "8dir", "16dir"):
    raise ValueError(f"predict_direction must be 'inline', 'xline', 'both', '4dir', '8dir' or '16dir', "
                     f"got {predict_direction!r}")
predict_axis = "crossline" if predict_direction == "xline" else "inline"   # segyio terms
predict_stride = 2             # every Nth line
predict_line_range = (1000, 1100)   # (start, end) inclusive -- MUST be set to run Cell 3 or Cell 4

# Which checkpoints to consider. None = auto-discover every
# segmentation_*_final.pt in out_dir. Or give explicit paths, e.g.:
#   checkpoint_paths=[os.path.join(ROOT, "segmentation_output", "checkpoints", "segmentation_unet_final.pt")]
# Of the candidates, ONLY the best one is used for prediction: highest k-fold
# mean minority F1 saved by training (when every candidate has one), else
# highest single hold-out-line minority_f1.
checkpoint_paths = None

# Tiles per forward call in predict_line -- purely a GPU speed knob, no
# effect on predictions. Independent of which checkpoint is loaded (unlike
# mc_samples, which comes from each checkpoint's own
# recorded settings) since batching a forward pass doesn't change its
# output. Raise it if GPU is at 100% with lots of spare VRAM; lower it on
# a CUDA out-of-memory error.
infer_batch_size = 128

# P2 -- tile step for prediction, as a fraction of the tile size (the
# checkpoint's patch): 0.5 = half a tile, every pixel covered by ~4 tiles --
# step 96 for 192 px tiles, 160 for 320 px tiles (multi-size models), so the
# time per section stays about the same whatever the tile size. None = the
# checkpoint's own stride_infer. Half a tile instead of a quarter changes
# few pixels (mostly on class boundaries) and is several times faster.
tile_step_fraction = 0.5

# P3 -- mixed precision (fp16) on the GPU. Measured 1.4x faster, with
# differences no larger than run-to-run MC-dropout randomness.
use_fp16 = True

# P6 -- lines built ahead in a background thread (read, 2.5D neighbours,
# normalization, no-data mask) while the GPU predicts the current one, in
# the cube runs (Cell 4, both modes). 0 = off.
prefetch_lines = 2
# P8 -- each line's post-processing (combining directions, despeckle,
# writing to the cubes) done in a background thread, in line order, while
# the GPU predicts the next line. Number of lines allowed to wait. 0 = off.
background_postprocess = 2

# cube_arch: optional safety check -- the architecture you expect the cube to
# be built from. Cell 1 keeps only one model (the best by k-fold score); if it
# isn't this one, the script stops. None = no check. To build the cube from a
# different model, set checkpoint_paths instead.
cube_arch = None

# How seismic is drawn in the comparison figures. Display only.
#   "gray"         black = negative, white = positive
#   "petrel"       Petrel's "Seismic (default)" colour table: pale cyan/blue =
#                  negative, grey = zero, brown/red/orange/yellow = positive
seismic_colormap = "gray"
L.set_seismic_colormap(seismic_colormap)
# Colours span -limit..+limit in normalized amplitude (data is z-scored and
# clipped, so values rarely exceed ~3.5). Raise for LESS contrast, lower for
# more. In napari you can also drag the Seismic layer's contrast slider live.
seismic_display_limit = 3.0
L.set_seismic_display_limit(seismic_display_limit)

# =============================================================================
#  ADVANCED CONFIG -- rarely touched.
# =============================================================================

CFG = SimpleNamespace(
    # --- quick config, threaded through -- edit the variables above, not these
    predict_from_volume=predict_from_volume,
    predict_volume_path=predict_volume_path,
    iline_byte=iline_byte,
    xline_byte=xline_byte,
    predict_direction=predict_direction,
    predict_axis=predict_axis,
    predict_stride=predict_stride,
    disagreement_class_name=disagreement_class_name,
    build_disagreement_cube=build_disagreement_cube,
    both_combine=both_combine,
    both_xline_range=both_xline_range,
    both_mc_samples_per_direction=both_mc_samples_per_direction,
    both_ram_gb=both_ram_gb,
    both_qc_figures=both_qc_figures,
    despeckle_cube=despeckle_cube,
    multi_mc_samples_per_direction=multi_mc_samples_per_direction,
    multi_ram_gb=multi_ram_gb,
    multi_margin=multi_margin,
    predict_line_range=predict_line_range,
    checkpoint_paths=checkpoint_paths,
    show_figures=show_figures,
    infer_batch_size=infer_batch_size,
    tile_step_fraction=tile_step_fraction,
    use_fp16=use_fp16,
    prefetch_lines=prefetch_lines,
    background_postprocess=background_postprocess,
    mask_no_data_zones=mask_no_data_zones,
    no_data_threshold_ratio=no_data_threshold_ratio,
    max_no_data_fraction=max_no_data_fraction,
    no_data_margin=no_data_margin,
    no_data_top=no_data_top,
    no_data_top_threshold=no_data_top_threshold,
    export_segy=export_segy,
    build_probability_cube=build_probability_cube,
    cube_arch=cube_arch,
    prob_cube_class_names=prob_cube_class_names,

    predict_dir=os.path.join(ROOT, "PredictedSeismic"),
    out_dir=os.path.join(ROOT, "segmentation_output"),
    segy_ext=("*.sgy", "*.segy", "*.SGY", "*.SEGY"),


    # --- 2.5D backward compatibility ---------------------------------------------
    # These fields only matter if a loaded checkpoint was trained with
    # use_25d=True; Cell 1/3 check each checkpoint's own saved use_25d and
    # only use these then. No separate context folder is needed -- neighbor
    # lines are read live from the 3D volume at predict_volume_path.
    train_dir=os.path.join(ROOT, "TrainingSeismic"),
    # Spacing between 2.5D context neighbours when predicting from a volume.
    # None = use the step the checkpoint recorded for that survey, or read it
    # from the volume's header for a survey the model never saw. Set a number
    # only to override a header you know is wrong.
    predict_context_increment=None,
)

# Same subfolder layout as train_segmentation.py -- must match, so
# this script finds what that one wrote. annotations aren't relevant here
# (this script never annotates), so there's no annot_dir to mirror.
CFG.checkpoint_dir = os.path.join(CFG.out_dir, "checkpoints")
CFG.predictions_2d_dir = os.path.join(CFG.out_dir, "predictions_2d")
CFG.predictions_3d_dir = os.path.join(CFG.out_dir, "predictions_3d")
CFG.figures_dir = os.path.join(CFG.out_dir, "figures")

os.makedirs(CFG.out_dir, exist_ok=True)
os.makedirs(CFG.predictions_2d_dir, exist_ok=True)
os.makedirs(CFG.predictions_3d_dir, exist_ok=True)
os.makedirs(CFG.figures_dir, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

plt.ion()


def show_fig(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(CFG.figures_dir, filename), dpi=150)
    if CFG.show_figures:
        plt.show(block=False)
        plt.pause(0.5)
    else:
        plt.close(fig)


def report_progress(done, total, what, t0, item=""):
    """One progress line, e.g. '  inline 2100 predicted -- 50% done (500 of
    1000 inlines predicted; 12.3 min elapsed, ~12 min left)'. `done` counts
    every requested line handled so far, skipped ones included. `item` names
    the line just predicted: the next line is built in the background, so
    its loading messages can print before this line's progress."""
    el = time.time() - t0
    eta = el / max(done, 1) * (total - done)
    head = f"{item} predicted -- " if item else ""
    print(f"  {head}{100 * done / max(total, 1):.0f}% done ({done} of {total} {what} predicted; "
          f"{el / 60:.1f} min elapsed, ~{eta / 60:.0f} min left)")


def list_segy(folder):
    files = []
    for pat in CFG.segy_ext:
        files.extend(glob.glob(os.path.join(folder, pat)))
    return sorted(set(files))


#%% [Cell 1] Load checkpoints
if CFG.checkpoint_paths is None:
    # Merge both locations rather than letting one silently win -- if
    # checkpoints end up split across the old flat layout and the new
    # checkpoints/ subfolder (e.g. only one architecture got retrained since
    # the reorg), this must not silently drop whichever one is in the older
    # location. On a name collision, the checkpoints/ copy wins (it's the
    # newer convention, presumably the more recent save).
    new_paths = glob.glob(os.path.join(CFG.checkpoint_dir, "segmentation_*_final.pt"))
    legacy_paths = glob.glob(os.path.join(CFG.out_dir, "segmentation_*_final.pt"))
    by_name = {os.path.basename(p): p for p in legacy_paths}
    by_name.update({os.path.basename(p): p for p in new_paths})
    ckpt_paths = sorted(by_name.values())

    legacy_only = [p for p in legacy_paths
                  if os.path.basename(p) not in {os.path.basename(x) for x in new_paths}]
    if legacy_only:
        print(f"Found {len(legacy_only)} checkpoint(s) still in the old flat location "
              f"({CFG.out_dir}), from before the checkpoints/ subfolder existed -- using "
              f"them alongside anything in checkpoints/. Consider moving them in: "
              f"{[os.path.basename(p) for p in legacy_only]}")
    searched = [CFG.checkpoint_dir, CFG.out_dir]
else:
    ckpt_paths = list(CFG.checkpoint_paths)
    searched = None

if not ckpt_paths:
    where = " or ".join(searched) if searched else "the path(s) in CFG.checkpoint_paths"
    raise FileNotFoundError(
        f"No checkpoints found in {where} matching 'segmentation_*_final.pt'. "
        f"Run train_segmentation.py through Cell 6 first (that's what "
        f"writes these), or set CFG.checkpoint_paths explicitly.")

MODELS = {}   # arch -> dict(model, bias, cfg_snapshot, metrics, line_index)
for p in ckpt_paths:
    model, bias, ckpt = L.load_checkpoint(p, DEVICE)
    arch = ckpt["arch"]
    snap = ckpt["cfg_snapshot"]

    # Build a per-checkpoint inference CFG: the snapshot's preprocessing
    # settings, plus THIS script's paths (snapshot never contains paths).
    infer_cfg = SimpleNamespace(**snap)
    # Paths are never in the snapshot -- attach this script's own.
    for k in ("train_dir", "predict_dir", "out_dir", "segy_ext", "predict_volume_path",
              "iline_byte", "xline_byte"):
        setattr(infer_cfg, k, getattr(CFG, k))

    line_index = None
    if snap.get("use_25d"):
        # Only scans for pre-exported neighbor files as a shortcut; the
        # checkpoint's own line_axes (in snap) each carry their own 3D
        # volume, so any neighbor not found here is still read live from
        # that volume -- no folder is required.
        line_index = L.build_line_index(
            [CFG.train_dir, CFG.predict_dir],
            snap["line_axes"], CFG.segy_ext)

    # Each checkpoint carries its OWN class scheme -- names, colours and
    # minority flags. Rebuild it here (without installing it globally) so
    # every checkpoint labels, colours and despeckles its output exactly the
    # way it was trained, even when several checkpoints trained under
    # different schemes are loaded at once. Older checkpoints that recorded
    # only class_names get scheme=None and fall back to names alone.
    scheme = L.scheme_from_checkpoint(ckpt)
    minority = list(scheme.minority_classes) if scheme else []

    MODELS[arch] = dict(model=model, bias=bias, cfg=infer_cfg, line_index=line_index,
                        in_channels=ckpt["in_channels"], metrics=ckpt["metrics"],
                        n_classes=ckpt["n_classes"], class_names=ckpt["class_names"],
                        scheme=scheme, minority=minority)
    print(f"  {arch}: loaded from {os.path.basename(p)} | "
          f"{ckpt['in_channels']} channel(s) | "
          f"classes: {ckpt['class_names']} | "
          f"metrics at save time: {ckpt['metrics']}")
    if scheme is None:
        print(f"    NOTE: this checkpoint predates full scheme recording -- it knows its "
              f"class NAMES but not its colours or minority flags. Figures fall back to "
              f"the default colormap and no per-class probability volumes are written "
              f"for it. Retrain to get a fully self-describing checkpoint.")

def norm_stats_for(m, cfg_used, axis=None, numbers=None, VOL=None):
    """
    Normalization statistics for one model's prediction.

    normalization="volume" (saved in the checkpoint): the statistics of the
    WHOLE volume being predicted, computed exactly as in training
    (L.volume_norm_stats, cached). For the training survey these are the
    numbers saved in the checkpoint; for another survey, that survey's own.
    Lines from the predict folder (no volume given) use the saved numbers.

    normalization="line" (older models): None for folder lines (each line
    normalizes itself), or statistics pooled over the requested volume lines.
    """
    if getattr(m["cfg"], "normalization", "line") == "volume":
        saved = m["cfg"].norm_stats
        if VOL is None:
            return tuple(saved)
        stats = L.volume_norm_stats(CFG.predict_volume_path, cfg_used, CFG.iline_byte,
                                    CFG.xline_byte,
                                    cache_dir=os.path.join(ROOT, "segmentation_output", "norm_stats"))
        if saved is not None and not np.allclose(stats, saved, rtol=1e-4):
            print(f"  NOTE: {os.path.basename(CFG.predict_volume_path)} statistics "
                  f"{np.round(stats, 3)} differ from the training volume's {np.round(saved, 3)} "
                  f"-- expected for another survey, not for the one trained on.")
        return stats
    if VOL is None:
        return None
    return L.compute_volume_norm_stats(VOL, axis, numbers, cfg_used)


# Keep only the best checkpoint (k-fold mean minority F1, else hold-out minority_f1).
if len(MODELS) > 1:
    # Prefer the k-fold mean (scored over every held-out line) when every
    # candidate has one; otherwise the single hold-out line's minority_f1.
    _key = ("kfold_mean_minority_f1"
            if all("kfold_mean_minority_f1" in m["metrics"] for m in MODELS.values())
            else "minority_f1")
    _scored = {a: m["metrics"].get(_key) for a, m in MODELS.items()}
    if any(s is None for s in _scored.values()):
        raise ValueError(f"Can't pick the best of {list(_scored)} -- some record no {_key}. "
                         f"Set checkpoint_paths to the one you want.")
    _keep = max(_scored, key=_scored.get)
    print(f"Using the best checkpoint, {_keep!r} (saved {_key}: "
          + ", ".join(f"{a}={s:.4f}" for a, s in sorted(_scored.items(), key=lambda t: -t[1])) + ")")
    MODELS = {_keep: MODELS[_keep]}

if CFG.tile_step_fraction is not None:
    for _a, _m in MODELS.items():
        _step = max(8, int(round(_m["cfg"].patch * CFG.tile_step_fraction / 8)) * 8)
        print(f"  [{_a}] tiles {_m['cfg'].patch} px, step {_m['cfg'].stride_infer} -> {_step} "
              f"(tile_step_fraction={CFG.tile_step_fraction})")
        _m["cfg"].stride_infer = _step
print(f"Prediction precision: {'fp16 (mixed)' if CFG.use_fp16 and DEVICE.type == 'cuda' else 'fp32'}")

print(f"\n{len(MODELS)} model(s) ready: {list(MODELS.keys())}")

# Configure the library's display scheme from the FIRST loaded checkpoint, so
# QC figures have a colormap to draw with. Per-checkpoint labelling still uses
# each model's own scheme; this only sets the default used by plotting helpers.
_first = next((m for m in MODELS.values() if m["scheme"]), None)
if _first is not None:
    L.configure_classes(L.snapshot_scheme(_first["scheme"]), verbose=False)
    print(f"Display scheme taken from the first loaded checkpoint: {L.CLASS_NAMES}")


#%% [Cell 2] Predict on every line in predict_dir, with every loaded model
PREFERRED_ARCH_ORDER = ["unet", "unetplusplus", "deeplabv3plus"]


def predict_across_models(name_hint, line_builder, export_fn_builder):
    """
    Shared by Cell 2 (folder-based) and Cell 3 (volume-based): for every
    loaded checkpoint, build ITS OWN line via line_builder(arch, m) (m = one
    MODELS[arch] dict; different checkpoints can legitimately use different
    settings), predict, export, and add a panel to one comparison figure.

    line_builder(arch, m) -> SeismicLine or None
    export_fn_builder(arch, m, ln) -> function(out_path, array) that writes
    one SEG-Y output for that checkpoint's line (folder-based: clones source
    headers via export_section_segy; volume-based: builds headers from
    scratch via export_volume_line_segy).
    """
    preds, lines_by_arch = {}, {}
    for arch, m in MODELS.items():
        ln = line_builder(arch, m)
        if ln is None:
            print(f"  SKIPPING {name_hint} for {arch}: couldn't build it.")
            continue

        expected_context_channels = m["in_channels"]
        if m["cfg"].use_25d and (ln.context is None or ln.context.shape[0] != expected_context_channels):
            print(f"  SKIPPING {ln.name} for {arch}: context channel mismatch "
                  f"({None if ln.context is None else ln.context.shape[0]} vs "
                  f"expected {expected_context_channels}).")
            continue

        prob, pred, unc = L.predict_line(m["model"], ln, m["cfg"].patch, m["cfg"].stride_infer,
                                         DEVICE, m["n_classes"], class_bias=m["bias"],
                                         mc_samples=m["cfg"].mc_samples,
                                         infer_batch_size=CFG.infer_batch_size,
                                        fp16=CFG.use_fp16)
        # This checkpoint's OWN minority set, not the configured scheme's --
        # the two only agree by coincidence if the schemes differ.
        _mop = L.default_min_object_pixels(m["cfg"], minority=m["minority"])
        pred_clean = L.clean_prediction(pred, prob, _mop, classes=list(_mop.keys()))
        preds[arch] = dict(prob=prob, pred=pred_clean, unc=unc)
        lines_by_arch[arch] = ln

        valid = ln.roi_mask
        frac = {name: float((pred_clean[valid] == k).mean())
               for k, name in enumerate(m["class_names"])}
        print(f"    [{arch}] {ln.name}  fraction of ROI:",
              {k: f"{v:.3f}" for k, v in frac.items()},
              f"| mean uncertainty {unc[valid].mean():.4f}")

        stem = os.path.join(CFG.predictions_2d_dir, f"{ln.name}_{arch}")
        if CFG.export_segy:
            export_fn = export_fn_builder(arch, m, ln)
            # SEG-Y is the only export format. Class indices per pixel; -1
            # marks excluded/not-evaluated pixels.
            pred_export = pred_clean.astype(np.float32)  # cast BEFORE assigning -1
            pred_export[pred_clean == L.IGNORE_INDEX] = -1.0  # uint8 wraparound trap
            pred_export = L.to_full_section(pred_export, ln, fill_value=-1)
            export_fn(stem + "_class.sgy", pred_export)
            # By NAME against THIS CHECKPOINT'S own scheme, not the library's
            # currently-configured indices -- those only mean the same thing
            # if the schemes match (see load_checkpoint's warning).
            for _c in m["minority"]:
                _p = L.to_full_section(prob[_c], ln)
                export_fn(f"{stem}_{m['class_names'][_c].lower()}_prob.sgy", _p)

    if not preds:
        return

    # Comparison figure: seismic (from any one successful line -- they all
    # share the same source even if cfg differed slightly), then one overlay
    # panel per architecture.
    order = [a for a in PREFERRED_ARCH_ORDER if a in preds] + \
           sorted(a for a in preds if a not in PREFERRED_ARCH_ORDER)
    ref_ln = lines_by_arch[order[0]]
    n = 1 + len(order)
    fig, axes = plt.subplots(n, 1, figsize=(15, 4 * n), sharex=True)
    ref_aspect = L.display_aspect(ref_ln, MODELS[order[0]]["cfg"].vertical_exaggeration)
    axes[0].imshow(ref_ln.seismic, aspect=ref_aspect, **L.seismic_imshow_kw())
    axes[0].set_title(f"{ref_ln.name} -- seismic")
    for i, arch in enumerate(order, start=1):
        ln_i = lines_by_arch[arch]
        asp_i = L.display_aspect(ln_i, MODELS[arch]["cfg"].vertical_exaggeration)
        L.overlay_classes(axes[i], ln_i.seismic, preds[arch]["pred"], ln_i.roi_mask, aspect=asp_i)
        axes[i].set_title(f"{arch} prediction overlay")
    for a in axes:
        a.set_ylabel("Sample")
    axes[-1].set_xlabel("Trace")
    show_fig(fig, f"pred_{ref_ln.name}_comparison.png")


predict_files = list_segy(CFG.predict_dir)
if not predict_files:
    print(f"No SEG-Y files in {CFG.predict_dir} -- skipping folder-based prediction "
          f"(this is fine if you're only using predict_from_volume / Cell 3).")
else:
    print(f"Applying {list(MODELS.keys())} to {len(predict_files)} line(s)\n")

    t0_files = time.time()
    for i_fp, fp in enumerate(predict_files, start=1):
        def _line_builder(arch, m, fp=fp):
            ln = L.prepare_line(fp, m["cfg"], line_index=m["line_index"],
                                norm_stats=norm_stats_for(m, m["cfg"]))
            if ln is not None and CFG.mask_no_data_zones:
                L.apply_no_data_mask_override(ln, **L.no_data_kwargs(CFG))
            return ln

        def _export_builder(arch, m, ln, fp=fp):
            def _export(out, arr, crop_to_window=False):
                L.export_section_segy(fp, out, arr)
            return _export

        predict_across_models(os.path.basename(fp), _line_builder, _export_builder)
        report_progress(i_fp, len(predict_files), "lines", t0_files, os.path.basename(fp))

    print(f"\nDone with folder-based prediction. Outputs in {CFG.out_dir}")


#%% [Cell 3] Predict directly from a 3D volume, every Nth line (optional)
#
#   Reads lines straight out of a 3D SEG-Y volume -- no per-line export
#   needed. Off by default. REQUIRES CFG.predict_line_range -- start with a
#   bounded chunk before ever pointing this at a whole survey.
#
#   Normalization follows each checkpoint's own cfg_snapshot (norm_stats_for):
#   a model trained with normalization="volume" gets the whole volume's
#   statistics, exactly as in training (for the training survey, the numbers
#   saved in the checkpoint). Older models trained per line get statistics
#   pooled over the requested lines, computed once up front -- per line,
#   stitched lines would show amplitude banding.

if CFG.predict_from_volume:
    if CFG.predict_line_range is None:
        raise ValueError(
            "CFG.predict_from_volume=True requires CFG.predict_line_range to be set, e.g. "
            "(2100, 2140) -- start with a bounded range. Predicting an entire survey in one "
            "go is expensive and this is meant to be tried on a modest chunk first.")

    if CFG.predict_direction != CFG.predict_axis.replace("crossline", "xline"):
        print(f"predict_direction={CFG.predict_direction!r}: Cell 3 predicts INLINES only "
              f"(combining directions happens in the probability cube, Cell 4).")
    lo, hi = CFG.predict_line_range
    numbers = list(range(lo, hi + 1, CFG.predict_stride))
    print(f"Predicting {CFG.predict_axis} {lo}..{hi} step {CFG.predict_stride} "
          f"({len(numbers)} line(s)) directly from "
          f"{os.path.basename(CFG.predict_volume_path)} with {list(MODELS.keys())}\n")

    with L.open_volume(CFG.predict_volume_path, CFG.iline_byte, CFG.xline_byte) as VOL:
        norm_stats_by_arch = {}
        for arch, m in MODELS.items():
            if m["cfg"].use_25d:
                m["cfg"], patched = L.ensure_context_volume(m["cfg"], CFG.predict_axis,
                                                             CFG.predict_volume_path,
                                                             increment=CFG.predict_context_increment)
                if patched:
                    print(f"  [{arch}] 2.5D context on '{CFG.predict_axis}' will also read "
                          f"from {os.path.basename(CFG.predict_volume_path)} -- same volume "
                          f"as the predicted lines, no separate context export needed.")
            norm_stats_by_arch[arch] = norm_stats_for(m, m["cfg"], CFG.predict_axis, numbers, VOL)

        t0_vol = time.time()
        for i_num, number in enumerate(numbers, start=1):
            def _line_builder(arch, m, number=number):
                ln = L.build_line_from_volume(
                    VOL, CFG.predict_axis, number, m["cfg"],
                    norm_stats=norm_stats_by_arch[arch], line_index=m["line_index"])
                if ln is not None and not m.get("_context_checked"):
                    L.require_real_context(ln, m["cfg"], f" [{arch}]")
                    m["_context_checked"] = True
                if ln is not None and CFG.mask_no_data_zones:
                    L.apply_no_data_mask_override(ln, **L.no_data_kwargs(CFG))
                return ln

            def _export_builder(arch, m, ln, number=number):
                def _export(out, arr, crop_to_window=False):
                    L.export_volume_line_segy(out, arr, ln, CFG.predict_axis, number,
                                              crop_to_window=crop_to_window)
                return _export

            predict_across_models(f"{CFG.predict_axis} {number}", _line_builder, _export_builder)
            report_progress(i_num, len(numbers), f"{CFG.predict_axis}s", t0_vol,
                            f"{CFG.predict_axis} {number}")

    print(f"\nDone with volume-based prediction. {len(numbers)} line(s) requested. "
          f"Outputs in {CFG.out_dir}")


#%% [Cell 4] Assemble a 3D probability cube from ONE loaded checkpoint (optional)
#
#   Builds the 3D class and probability cubes from
#   a checkpoint already loaded in Cell 1 -- no retraining, no need to have
#   the training script's live CFG match what a checkpoint was trained
#   with. Every setting (patch, stride_infer, mc_samples,
#   clip_percentile, ...) comes from THIS checkpoint's own cfg_snapshot,
#   the same self-contained-checkpoint principle Cells 1-3 already use.
#
#   The cube is built from the one model Cell 1 kept (the best by k-fold
#   score). To build it from another architecture, set checkpoint_paths to
#   that model's checkpoint.
#
#   -1.0 means "not evaluated" (outside ROI), kept distinct from a real 0.0
#   probability -- matters if you later run connected-component or gap-
#   classification analysis on the cube.

def _columns_of(varying_numbers, wanted):
    """Position of each wanted line number in a section's trace-number array (-1 = absent)."""
    pos = {int(n): i for i, n in enumerate(np.asarray(varying_numbers))}
    return np.array([pos.get(int(n), -1) for n in wanted], dtype=np.int64)


def _both_qc_figure(ln, m, arch, pred_il, pred_both, dis, dis_name, mc_dir):
    asp = L.display_aspect(ln, m["cfg"].vertical_exaggeration)
    fig, axes = plt.subplots(4, 1, figsize=(15, 16), sharex=True)
    axes[0].imshow(ln.seismic, aspect=asp, **L.seismic_imshow_kw())
    axes[0].set_title(f"{ln.name} -- seismic")
    L.overlay_classes(axes[1], ln.seismic, pred_il, ln.roi_mask, aspect=asp)
    axes[1].set_title(f"{arch} -- inline only ({mc_dir} MC samples)")
    L.overlay_classes(axes[2], ln.seismic, pred_both, ln.roi_mask, aspect=asp)
    axes[2].set_title(f"{arch} -- inline + crossline, combine={CFG.both_combine} "
                      f"({2 * mc_dir} MC samples)")
    im = axes[3].imshow(np.ma.masked_less(dis, 0), aspect=asp, cmap="magma", vmin=0, vmax=1,
                        interpolation="nearest")
    axes[3].set_title(f"Direction disagreement |p_inline - p_xline|, {dis_name}")
    # Colour bar in an inset, so the four panels keep the same width and align.
    fig.colorbar(im, cax=axes[3].inset_axes([1.01, 0.0, 0.015, 1.0]))
    for a in axes:
        a.set_ylabel("Sample")
    axes[-1].set_xlabel("Trace")
    show_fig(fig, f"both_{arch}_{ln.name}.png")


def build_both_cube(arch, m, inline_numbers, prob_cube_classes, tag):
    """
    predict_direction = "both": every requested inline is predicted as usual,
    and every crossline (or those in both_xline_range) is predicted too. At
    each pixel the two directions' class probabilities are combined
    (CFG.both_combine: "mean" = averaged, "max" = per-class maximum,
    renormalized) and the class is the argmax of the result.

    Pass 1 predicts the crosslines and stores, for the requested inlines
    only, their probabilities in a float16 scratch file laid out in blocks
    of inlines, so pass 2 can read each block back with one sequential read.
    Pass 2 predicts each inline, picks up the matching crossline column,
    averages, cleans, and streams the cubes to disk like the single-
    direction path. Pixels with no crossline prediction (outside
    both_xline_range, a skipped crossline, crossline no-data) keep the
    inline-only probability, and get -1 in the disagreement cube.

    Both directions use ONE normalization (computed on the inlines), so the
    only difference between them is the viewing direction.
    """
    C = m["n_classes"]
    mc_dir = CFG.both_mc_samples_per_direction or max(1, int(np.ceil(m["cfg"].mc_samples / 2)))
    dis_idx = L.resolve_class_indices(m["class_names"], [CFG.disagreement_class_name])
    if not dis_idx:
        raise ValueError(f"disagreement_class_name={CFG.disagreement_class_name!r} is not a class of "
                         f"this checkpoint ({m['class_names']}).")
    dis_c = dis_idx[0]
    dis_label = CFG.disagreement_class_name.lower()
    inline_numbers = list(inline_numbers)
    n_il = len(inline_numbers)
    scratch_xl = os.path.join(CFG.predictions_3d_dir, f"_scratch_xline_probs_{tag}.npy")

    with L.open_volume(CFG.predict_volume_path, CFG.iline_byte, CFG.xline_byte) as VOL:
        all_xl = np.asarray(VOL.xlines)
        n_xl = len(all_xl)
        xl_pos = {int(x): j for j, x in enumerate(all_xl)}
        if CFG.both_xline_range is not None:
            xlo, xhi = CFG.both_xline_range
            xl_pred = [int(x) for x in all_xl if xlo <= x <= xhi]
        else:
            xl_pred = [int(x) for x in all_xl]
        if not xl_pred:
            raise ValueError(f"both_xline_range={CFG.both_xline_range} contains no crossline of this "
                             f"volume ({all_xl.min()}..{all_xl.max()}).")
        H = len(VOL.samples)

        # Inline columns per RAM block; scratch holds (block, crossline, class, sample, inline).
        bytes_per_inline = n_xl * C * H * 2
        B = int(max(1, min(n_il, (CFG.both_ram_gb * 1e9) // bytes_per_inline)))
        n_blocks = int(np.ceil(n_il / B))
        print(f"\n'both' cube for {arch}: {len(xl_pred)} crossline(s) + {n_il} inline(s), "
              f"{mc_dir} MC sample(s) per direction.\n"
              f"  Scratch file for crossline probabilities: {n_blocks * B * bytes_per_inline / 1e9:.1f} GB "
              f"on disk in {CFG.predictions_3d_dir} (deleted at the end); "
              f"{B} inline(s) per {B * bytes_per_inline / 1e9:.1f} GB block in RAM.")
        if CFG.predict_stride > 1:
            print(f"  NOTE: inline step is {CFG.predict_stride}, but the crossline pass still predicts "
                  f"every crossline -- most of the run time goes there. 'both' pays off for dense cubes.")

        if m["cfg"].use_25d:
            cfg_il = L.ensure_context_volume(m["cfg"], "inline", CFG.predict_volume_path,
                                             increment=CFG.predict_context_increment)[0]
            cfg_xl = L.ensure_context_volume(m["cfg"], "crossline", CFG.predict_volume_path,
                                             increment=CFG.predict_context_increment)[0]
        else:
            cfg_il = cfg_xl = m["cfg"]
        norm_stats = norm_stats_for(m, cfg_il, "inline", inline_numbers, VOL)

        def _predict(ln):
            prob, _, _ = L.predict_line(m["model"], ln, m["cfg"].patch, m["cfg"].stride_infer,
                                        DEVICE, C, class_bias=m["bias"], mc_samples=mc_dir,
                                        mask_to_roi=False, infer_batch_size=CFG.infer_batch_size,
                                        fp16=CFG.use_fp16)
            return prob

        def _prepare(ln):
            if CFG.mask_no_data_zones:
                L.apply_no_data_mask_override(ln, **L.no_data_kwargs(CFG))
            return ln

        # ---- Pass 1: crosslines -> scratch --------------------------------
        store = np.lib.format.open_memmap(scratch_xl, mode="w+", dtype=np.float16,
                                          shape=(n_blocks, n_xl, C, H, B))
        done = np.zeros(n_xl, dtype=bool)
        t0 = time.time()
        def _build_xl(x):   # runs in the background thread (see L.prefetch_lines)
            ln = L.build_line_from_volume(VOL, "crossline", x, cfg_xl, verbose=False,
                                          norm_stats=norm_stats, line_index=m["line_index"])
            if ln is not None and ln.shape[0] == H:
                _prepare(ln)
            return ln

        def _store_xl(x, ln, prob):   # runs in the post-processing thread, in order
            prob = prob.astype(np.float16)
            prob[:, ~ln.roi_mask] = np.nan
            cols = _columns_of(ln.varying_axis_numbers, inline_numbers)
            sel = np.full((C, H, n_il), np.nan, dtype=np.float16)
            ok = cols >= 0
            sel[:, :, ok] = prob[:, :, cols[ok]]
            j = xl_pos[x]
            for b in range(n_blocks):
                part = sel[:, :, b * B:(b + 1) * B]
                store[b, j, :, :, :part.shape[2]] = part
            done[j] = True

        context_checked = False
        with L.OrderedBackgroundWorker(CFG.background_postprocess) as post:
            for k, (x, ln) in enumerate(L.prefetch_lines(xl_pred, _build_xl, CFG.prefetch_lines)):
                if ln is None:
                    print(f"  crossline {x}: couldn't build it -- inline-only there.")
                    continue
                if not context_checked:
                    L.require_real_context(ln, cfg_xl, " (first crossline of the 'both' cube)")
                    context_checked = True
                if ln.shape[0] != H:
                    print(f"  crossline {x}: {ln.shape[0]} samples, expected {H} -- skipped.")
                    continue
                post.submit(_store_xl, x, ln, _predict(ln))
                if (k + 1) % 25 == 0 or k + 1 == len(xl_pred):   # lines load silently here
                    report_progress(k + 1, len(xl_pred), "crosslines (pass 1 of 2)", t0)
        store.flush()
        if not done.any():
            raise RuntimeError("No crossline could be predicted -- check the volume and both_xline_range.")

        # ---- Pass 2: inlines, average, stream cubes -------------------------
        class_acc, prob_accs, dis_acc = None, {}, None
        cube_numbers, trace_xy_by_number = [], {}
        varying_ref = ref_z_start = ref_dz = None
        qc_k = set(np.unique(np.linspace(0, n_il - 1, max(CFG.both_qc_figures, 0)).round().astype(int))) \
            if CFG.both_qc_figures > 0 else set()
        S = dict(n_with_xl=0, n_class_differs=0, n_str=0, n_str_dis50=0, sum_str_dis=0.0)
        qc_ready = []   # QC figure data from the post-processing thread; drawn on the main thread
        cache_b, cache = -1, None
        _mop = L.default_min_object_pixels(m["cfg"], minority=m["minority"])
        t0 = time.time()

        def _build_il(number):   # runs in the background thread (see L.prefetch_lines)
            ln = L.build_line_from_volume(VOL, "inline", number, cfg_il, verbose=False,
                                          norm_stats=norm_stats, line_index=m["line_index"])
            if ln is not None and ln.shape == (H, n_xl):
                _prepare(ln)
            return ln

        def _finish_il(k, number, ln, prob_il, p_xl):   # runs in the post-processing thread, in order
            has_xl = np.isfinite(p_xl).all(axis=0) & ln.roi_mask

            prob = prob_il.copy()
            if CFG.both_combine == "max":
                pm = np.maximum(prob_il[:, has_xl], p_xl[:, has_xl])
                prob[:, has_xl] = pm / np.maximum(pm.sum(0, keepdims=True), 1e-8)
            else:
                prob[:, has_xl] = 0.5 * (prob_il[:, has_xl] + p_xl[:, has_xl])
            pred = prob.argmax(0).astype(np.uint8)

            dis = np.full((H, n_xl), -1.0, dtype=np.float32)
            dis[has_xl] = np.abs(prob_il[dis_c] - p_xl[dis_c])[has_xl]

            # Summary counts (pixels with both directions only)
            cls_il = prob_il.argmax(0)
            cls_xl = np.nan_to_num(p_xl, nan=-1.0).argmax(0)
            S["n_with_xl"] += int(has_xl.sum())
            S["n_class_differs"] += int((has_xl & (cls_il != cls_xl)).sum())
            is_str = has_xl & (pred == dis_c)
            S["n_str"] += int(is_str.sum())
            S["sum_str_dis"] += float(dis[is_str].sum())
            S["n_str_dis50"] += int((is_str & (dis > 0.5)).sum())

            pred_masked = pred.copy()
            pred_masked[~ln.roi_mask] = L.IGNORE_INDEX
            pred_clean = (L.clean_prediction(pred_masked, prob, _mop, classes=list(_mop.keys()))
                          if CFG.despeckle_cube else pred_masked)
            pred_export = pred_clean.astype(np.float32)
            pred_export[pred_clean == L.IGNORE_INDEX] = -1.0
            class_acc.add(L.to_full_section(pred_export, ln, fill_value=-1.0))
            for c, acc in prob_accs.items():
                p = prob[c].copy()
                p[~ln.roi_mask] = -1.0
                acc.add(L.to_full_section(p, ln, fill_value=-1.0))
            dis[~ln.roi_mask] = -1.0
            if dis_acc is not None:
                dis_acc.add(L.to_full_section(dis, ln, fill_value=-1.0))

            if k in qc_k:
                pil = cls_il.astype(np.uint8)
                pil[~ln.roi_mask] = L.IGNORE_INDEX
                if CFG.despeckle_cube:
                    pil = L.clean_prediction(pil, prob_il, _mop, classes=list(_mop.keys()))
                qc_ready.append((ln, pil, pred_clean, dis))   # matplotlib stays on the main thread

            cube_numbers.append(number)
            trace_xy_by_number[number] = ln.trace_xy

        def _draw_qc():
            while qc_ready:
                ln_q, pil_q, pred_q, dis_q = qc_ready.pop(0)
                _both_qc_figure(ln_q, m, arch, pil_q, pred_q, dis_q, CFG.disagreement_class_name, mc_dir)

        with L.OrderedBackgroundWorker(CFG.background_postprocess) as post:
            for k, (number, ln) in enumerate(L.prefetch_lines(inline_numbers, _build_il, CFG.prefetch_lines)):
                if ln is None:
                    print(f"  inline {number}: couldn't build it -- skipped.")
                    continue
                if class_acc is None:
                    L.require_real_context(ln, cfg_il, " (first inline of the 'both' cube)")
                if ln.shape != (H, n_xl):
                    print(f"  inline {number}: shape {ln.shape}, expected {(H, n_xl)} -- skipped.")
                    continue
                if class_acc is None:
                    varying_ref, ref_z_start, ref_dz = ln.varying_axis_numbers, ln.z_start, ln.sample_interval
                    shape_2d = (ln.n_samples_full, n_xl)
                    class_acc = L.CubeAccumulator(n_il, shape_2d, os.path.join(
                        CFG.predictions_3d_dir, f"_scratch_class_cube_{tag}.npy"))
                    for c, label in prob_cube_classes.items():
                        prob_accs[c] = L.CubeAccumulator(n_il, shape_2d, os.path.join(
                            CFG.predictions_3d_dir, f"_scratch_{label}_prob_cube_{tag}.npy"))
                    if CFG.build_disagreement_cube:
                        dis_acc = L.CubeAccumulator(n_il, shape_2d, os.path.join(
                            CFG.predictions_3d_dir, f"_scratch_{dis_label}_dir_diff_cube_{tag}.npy"))

                prob_il = _predict(ln)

                b, kk = divmod(k, B)
                if b != cache_b:
                    cache = None
                    gc.collect()
                    cache = np.array(store[b])          # (n_xl, C, H, B), one sequential read
                    cache_b = b
                p_xl = cache[:, :, :, kk].transpose(1, 2, 0).astype(np.float32)   # (C, H, n_xl), a copy
                p_xl[:, :, ~done] = np.nan
                post.submit(_finish_il, k, number, ln, prob_il, p_xl)
                _draw_qc()
                if (k + 1) % 25 == 0 or k + 1 == n_il:   # lines load silently here
                    report_progress(k + 1, n_il, "inlines (pass 2 of 2)", t0)
        _draw_qc()

    # Scratch for crossline probabilities is no longer needed.
    store = None
    cache = None
    gc.collect()
    L._remove_quietly(scratch_xl)

    if not cube_numbers:
        print("No inlines built for the 'both' cube -- nothing to write.")
        return

    print(f"\nDirection comparison ({arch}, pixels that have both directions: "
          f"{S['n_with_xl']:,}):\n"
          f"  inline-only and crossline-only classes differ on "
          f"{100 * S['n_class_differs'] / max(S['n_with_xl'], 1):.2f}% of them\n"
          f"  combined ({CFG.both_combine}) {CFG.disagreement_class_name} pixels: {S['n_str']:,}; mean |p_inline - p_xline| = "
          f"{S['sum_str_dis'] / max(S['n_str'], 1):.3f}; {100 * S['n_str_dis50'] / max(S['n_str'], 1):.1f}% have a "
          f"difference > 0.5 (strongly direction-dependent)")

    class_cube = class_acc.finalize()
    prob_cubes = {c: acc.finalize() for c, acc in prob_accs.items()}
    dis_cube = dis_acc.finalize() if dis_acc is not None else None
    print(f"Cube shape (inlines, samples, traces): {class_cube.shape}")

    written = []
    outputs = [(f"class_cube_{tag}.sgy", class_cube)] + \
              ([(f"{dis_label}_dir_diff_cube_{tag}.sgy", dis_cube)] if dis_cube is not None else []) + \
              [(f"{prob_cube_classes[c]}_prob_cube_{tag}.sgy", cube) for c, cube in prob_cubes.items()]
    for fname, cube in outputs:
        L.export_volume_cube_segy(os.path.join(CFG.predictions_3d_dir, fname), cube, "inline",
                                  cube_numbers, trace_xy_by_number, varying_ref, ref_z_start, ref_dz)
        written.append(fname)

    # Drop every reference before deleting the scratch files (Windows locks
    # memory-mapped files while any reference is alive -- see the note in the
    # single-direction path below).
    del class_cube, dis_cube
    prob_cubes.clear()
    outputs = None
    cube = None
    gc.collect()
    class_acc.release()
    if dis_acc is not None:
        dis_acc.release()
    for acc in prob_accs.values():
        acc.release()

    print("Saved " + ", ".join(written) + ".")
    print(f"Class cube values are class indices "
          f"({', '.join(f'{i}={n}' for i, n in enumerate(m['class_names']))}); -1 = not evaluated."
          + (f" The {dis_label}_dir_diff cube is |p_inline - p_xline| (-1 = not evaluated or no "
             f"crossline prediction there)." if dis_acc is not None else ""))


def _context_grid_step(cfg_ax, axis, line_numbers):
    """2.5D neighbour spacing of `axis` in grid steps (the increment, in line
    numbers, divided by the survey's line-number step)."""
    inc = 1
    for ax in cfg_ax.line_axes:
        if (ax.get("segyio_axis", ax["name"]) == axis
                and L.same_volume_file(ax.get("volume"), CFG.predict_volume_path)):
            inc = ax.get("increment", 1)
            break
    line_step = abs(int(line_numbers[1]) - int(line_numbers[0])) if len(line_numbers) > 1 else 1
    return inc / line_step


def build_multi_cube(arch, m, inline_numbers, prob_cube_classes, tag, n_directions):
    """
    predict_direction = "4dir" / "8dir": vertical sections in n_directions
    directions (0 = inline, 90 = crossline, every 180/n deg), each direction's
    class probabilities spread back onto the grid, AVERAGED over the
    directions per voxel, then argmax (see the MULTI-DIRECTION section of
    seismic_seg_lib).

    The area -- the inlines spanned by inline_numbers x the crosslines in
    both_xline_range (None = all) -- is predicted tile by tile (multi_ram_gb),
    each tile loaded with a multi_margin-trace margin. Every requested inline
    is written to the cubes. Finished tiles are recorded next to the scratch
    files, so a stopped run resumes where it was. Traces that are all zero
    (e.g. a survey's empty corners) get -1, as no-data.
    """
    import json
    C = m["n_classes"]
    angles = L.direction_angles(n_directions)
    mc_dir = CFG.multi_mc_samples_per_direction or max(1, int(np.ceil(m["cfg"].mc_samples / n_directions)))
    _mop = L.default_min_object_pixels(m["cfg"], minority=m["minority"])

    with L.open_volume(CFG.predict_volume_path, CFG.iline_byte, CFG.xline_byte) as VOL:
        ilines, xlines = np.asarray(VOL.ilines), np.asarray(VOL.xlines)
        samples = np.asarray(VOL.samples)
        NI, NX, H = len(ilines), len(xlines), len(samples)
        z0, dz = float(samples[0]), float(samples[1] - samples[0])
        il_pos = {int(v): k for k, v in enumerate(ilines)}
        missing = [int(n) for n in inline_numbers if int(n) not in il_pos]
        if missing:
            print(f"  {len(missing)} requested inline(s) not in the volume -- skipped "
                  f"(first: {missing[0]}).")
        rows = sorted(il_pos[int(n)] for n in inline_numbers if int(n) in il_pos)
        if not rows:
            raise ValueError("None of the requested inlines is in the volume.")
        row_out = {r: k for k, r in enumerate(rows)}
        out_numbers = [int(ilines[r]) for r in rows]
        i_lo, i_hi = rows[0], rows[-1] + 1
        if CFG.both_xline_range is not None:
            cols = np.where((xlines >= CFG.both_xline_range[0]) & (xlines <= CFG.both_xline_range[1]))[0]
            if not len(cols):
                raise ValueError(f"both_xline_range={CFG.both_xline_range} contains no crossline of "
                                 f"this volume ({xlines.min()}..{xlines.max()}).")
            j_lo, j_hi = int(cols[0]), int(cols[-1]) + 1
        else:
            j_lo, j_hi = 0, NX
        xl_out = xlines[j_lo:j_hi]

        # Trace coordinates (export) and bin size (rotated sections need square bins)
        if VOL.tracecount != NI * NX:
            raise ValueError(f"{os.path.basename(CFG.predict_volume_path)} is not a full rectangle "
                             f"of {NI} x {NX} traces -- '{CFG.predict_direction}' needs one.")
        rx = VOL.attributes(L.segyio.TraceField.CDP_X)[:].astype(np.float64)
        ry = VOL.attributes(L.segyio.TraceField.CDP_Y)[:].astype(np.float64)
        if np.all(rx == 0) and np.all(ry == 0):
            rx = VOL.attributes(L.segyio.TraceField.SourceX)[:].astype(np.float64)
            ry = VOL.attributes(L.segyio.TraceField.SourceY)[:].astype(np.float64)
        sc = VOL.attributes(L.segyio.TraceField.SourceGroupScalar)[:].astype(np.float64)
        mult = np.ones_like(sc)
        mult[sc < 0] = 1.0 / np.abs(sc[sc < 0])
        mult[sc > 0] = sc[sc > 0]
        xy = np.stack([rx * mult, ry * mult], 1).reshape(NI, NX, 2)
        d_il = float(np.median(np.linalg.norm(xy[1:, ::50] - xy[:-1, ::50], axis=-1)))
        d_xl = float(np.median(np.linalg.norm(xy[::50, 1:] - xy[::50, :-1], axis=-1)))
        if not 0.95 < d_il / d_xl < 1.05:
            raise ValueError(f"Bins are not square ({d_il:.2f} m between inlines, {d_xl:.2f} m between "
                             f"crosslines): rotated sections would be stretched. Use 'inline', "
                             f"'xline' or 'both' for this survey.")
        trace_xy_by_number = {int(ilines[r]): xy[r, j_lo:j_hi] for r in rows}
        del xy, rx, ry, sc, mult

        # 2.5D context: parallel neighbour sections at the model's spacing
        if m["cfg"].use_25d:
            cfg_il = L.ensure_context_volume(m["cfg"], "inline", CFG.predict_volume_path,
                                             increment=CFG.predict_context_increment)[0]
            cfg_xl = L.ensure_context_volume(m["cfg"], "crossline", CFG.predict_volume_path,
                                             increment=CFG.predict_context_increment)[0]
            R = int(m["cfg"].context_radius)
            steps = {"inline": _context_grid_step(cfg_il, "inline", ilines),
                     "crossline": _context_grid_step(cfg_xl, "crossline", xlines)}
        else:
            cfg_il, R, steps = m["cfg"], 0, {"inline": 1.0, "crossline": 1.0}
        norm_stats = norm_stats_for(m, cfg_il, "inline", out_numbers, VOL)
        if norm_stats is None:
            raise ValueError("No normalization statistics for the multi-direction cube.")

        # Tiles
        M = int(CFG.multi_margin)
        T = L.multi_direction_tile_size(C, H, M, CFG.multi_ram_gb)
        ei = np.linspace(i_lo, i_hi, int(np.ceil((i_hi - i_lo) / T)) + 1).astype(int)
        ej = np.linspace(j_lo, j_hi, int(np.ceil((j_hi - j_lo) / T)) + 1).astype(int)
        tiles = [(a, b) for a in range(len(ei) - 1) for b in range(len(ej) - 1)]
        print(f"\n'{CFG.predict_direction}' cube for {arch}: {n_directions} directions "
              f"({', '.join(f'{a:g}' for a in angles)} deg; 0 = inline), {mc_dir} MC sample(s) per "
              f"direction, combined by mean.\n"
              f"  Area: inlines {ilines[i_lo]}-{ilines[i_hi - 1]}, crosslines {xl_out[0]}-{xl_out[-1]}; "
              f"{len(out_numbers)} inline(s) written. Bins {d_il:.1f} x {d_xl:.1f} m. "
              f"2.5D: {2 * R + 1} channel(s), neighbours every {steps['inline']:g} (inline-like) / "
              f"{steps['crossline']:g} (crossline-like) grid step(s).\n"
              f"  {len(tiles)} tile(s) of up to {T} x {T} traces, margin {M}; "
              f"despeckle {'ON' if CFG.despeckle_cube else 'off'}.")

        # Scratch cubes (inline, sample, crossline) + progress, kept until the end
        base = os.path.join(CFG.predictions_3d_dir, f"_scratch_multi_{tag}")
        prog_fp = base + "_progress.json"
        done = json.load(open(prog_fp)) if os.path.exists(prog_fp) else []
        shape = (len(out_numbers), H, len(xl_out))
        cubes = {}
        # "second": each voxel's runner-up class, kept so despeckling can run on
        # whole inlines once every tile is done -- done per tile, an object
        # crossing a tile edge would be cut in two there and its pieces judged
        # (and possibly removed) separately.
        keys = [("class", np.int8)] + [(f"p{c}", np.float16) for c in prob_cube_classes]
        if CFG.despeckle_cube:
            keys.append(("second", np.int8))
        for key, dt in keys:
            fp = f"{base}_{key}.npy"
            resume = bool(done) and os.path.exists(fp)
            cubes[key] = np.lib.format.open_memmap(fp, mode="r+" if resume else "w+", dtype=dt, shape=shape)
        if done and not all(os.path.exists(f"{base}_{k}.npy") for k in cubes):
            done = []
        if done:
            print(f"  Resuming: {len(done)} of {len(tiles)} tile(s) already done.")

        t_all = time.time()
        for a, b in tiles:
            key = f"{a}_{b}"
            if key in done:
                continue
            ti, tj = int(ei[a]), int(ej[b])
            nTi, nTj = int(ei[a + 1] - ti), int(ej[b + 1] - tj)
            if not any(ti <= r < ti + nTi for r in rows):
                done.append(key)
                continue
            bi0, bj0 = max(0, ti - M), max(0, tj - M)
            bi1, bj1 = min(NI, ti + nTi + M), min(NX, tj + nTj + M)
            print(f"\n  Tile {len(done) + 1}/{len(tiles)}: inlines {ilines[ti]}-{ilines[ti + nTi - 1]}, "
                  f"crosslines {xlines[tj]}-{xlines[tj + nTj - 1]} ({nTi} x {nTj} traces)")
            t0 = time.time()
            V = np.empty((bi1 - bi0, bj1 - bj0, H), dtype=np.float32)
            for k in range(bi1 - bi0):
                V[k] = VOL.iline[int(ilines[bi0 + k])][bj0:bj1]
            dead = (V[ti - bi0:ti - bi0 + nTi, tj - bj0:tj - bj0 + nTj] == 0).all(-1)   # (nTi, nTj)
            mean, _ = L.predict_multi_direction_tile(
                m["model"], V, (bi0, bj0), (ti, tj), (nTi, nTj), angles,
                n_classes=C, class_bias=m["bias"], mc_samples=mc_dir, patch=m["cfg"].patch,
                stride=m["cfg"].stride_infer, device=DEVICE, norm_stats=norm_stats,
                context_radius=R, context_step=steps, z_start=z0, sample_interval=dz,
                trace_spacing=d_xl, model_no_data=m["cfg"],
                output_no_data=CFG if CFG.mask_no_data_zones else None,
                infer_batch_size=CFG.infer_batch_size, fp16=CFG.use_fp16,
                prefetch=CFG.prefetch_lines, post_workers=CFG.background_postprocess)
            del V
            for k in range(nTi):
                r = ti + k
                if r not in row_out:
                    continue
                pc = mean[k]                                          # (nTj, C, H)
                none = ~np.isfinite(pc).all(1) | dead[k][:, None]    # (nTj, H)
                pc = np.nan_to_num(pc, nan=0.0)
                cls = pc.argmax(1).astype(np.int16)                   # (nTj, H)
                cls[none] = -1
                o, c0 = row_out[r], tj - j_lo
                cubes["class"][o, :, c0:c0 + nTj] = cls.T.astype(np.int8)
                if CFG.despeckle_cube:
                    rest = pc.copy()
                    np.put_along_axis(rest, rest.argmax(1)[:, None, :], -np.inf, axis=1)
                    cubes["second"][o, :, c0:c0 + nTj] = rest.argmax(1).T.astype(np.int8)
                    del rest
                for c in prob_cube_classes:
                    pr = pc[:, c, :].astype(np.float16)
                    pr[none] = -1
                    cubes[f"p{c}"][o, :, c0:c0 + nTj] = pr.T
            del mean
            for cube in cubes.values():
                cube.flush()
            done.append(key)
            json.dump(done, open(prog_fp, "w"))
            torch.cuda.empty_cache()
            print(f"  Tile done in {(time.time() - t0) / 60:.1f} min "
                  f"(total {(time.time() - t_all) / 60:.1f} min)")

        # Despeckle whole inlines (see "second" above), the same rule as
        # L.clean_prediction on a 2D line: a minority-class object smaller
        # than min_object_pixels takes each pixel's runner-up class. If a run
        # stops part-way through this step, delete the scratch files and rerun:
        # resuming would despeckle some inlines twice.
        if CFG.despeckle_cube and "despeckled" not in done:
            t0 = time.time()
            n_changed = 0
            for o in range(shape[0]):
                cls = np.array(cubes["class"][o])                      # (H, nX), a copy
                p2 = cls.astype(np.uint8)
                p2[cls < 0] = L.IGNORE_INDEX
                sec = np.array(cubes["second"][o], dtype=np.intp)
                rank = np.zeros((C,) + cls.shape, np.float32)      # top 2, enough for the rule
                np.put_along_axis(rank, sec[None], 1.0, axis=0)
                np.put_along_axis(rank, np.where(cls < 0, sec, cls).astype(np.intp)[None], 2.0, axis=0)
                p2 = L.clean_prediction(p2, rank, _mop, classes=list(_mop.keys()))
                new = np.where(cls < 0, -1, p2.astype(np.int16)).astype(np.int8)
                n_changed += int((new != cls).sum())
                cubes["class"][o] = new
            del cls, sec, p2, rank, new   # no view may keep the scratch file open
            cubes["class"].flush()
            done.append("despeckled")
            json.dump(done, open(prog_fp, "w"))
            print(f"  Despeckled {shape[0]} whole inline(s) (min_object_pixels {_mop}): "
                  f"{n_changed} voxel(s) reassigned, {(time.time() - t0) / 60:.1f} min.")

    written = []
    outputs = [(f"class_cube_{tag}.sgy", "class")] + \
              [(f"{prob_cube_classes[c]}_prob_cube_{tag}.sgy", f"p{c}") for c in prob_cube_classes]
    for fname, key in outputs:
        L.export_volume_cube_segy(os.path.join(CFG.predictions_3d_dir, fname), cubes[key], "inline",
                                  out_numbers, trace_xy_by_number, xl_out, z0, dz)
        written.append(fname)

    # Drop every reference before deleting the scratch files (Windows locks
    # memory-mapped files while any reference is alive).
    paths = [f"{base}_{k}.npy" for k in cubes]
    cubes.clear()
    cube = None
    gc.collect()
    for fp in paths + [prog_fp]:
        L._remove_quietly(fp)

    print("Saved " + ", ".join(written) + ".")
    print(f"Class cube values are class indices "
          f"({', '.join(f'{i}={n}' for i, n in enumerate(m['class_names']))}); -1 = not evaluated.")


if CFG.build_probability_cube:
    if CFG.predict_line_range is None:
        raise ValueError("CFG.build_probability_cube=True requires CFG.predict_line_range.")

    # Cell 1 keeps only one model (the best by k-fold score, or the one named
    # in checkpoint_paths), so the cube is built from that one.
    arch = next(iter(MODELS))
    if CFG.cube_arch is not None and CFG.cube_arch != arch:
        raise ValueError(f"CFG.cube_arch={CFG.cube_arch!r}, but the loaded model is {arch!r} "
                         f"(Cell 1 keeps only the best one). To use another, set "
                         f"checkpoint_paths to its checkpoint.")
    m = MODELS[arch]

    lo, hi = CFG.predict_line_range
    cube_numbers_requested = list(range(lo, hi + 1, CFG.predict_stride))
    print(f"\nBuilding probability cube: {CFG.predict_axis} {lo}..{hi} step {CFG.predict_stride} "
          f"({len(cube_numbers_requested)} line(s) requested) from "
          f"{os.path.basename(CFG.predict_volume_path)}, checkpoint={arch}\n")

    _dir_tag = (f"both-{CFG.both_combine}" if CFG.predict_direction == "both"
                else f"{CFG.predict_direction}-mean" if CFG.predict_direction.endswith("dir")
                else CFG.predict_axis)
    tag = (f"{arch}_{_dir_tag}_{lo}-{hi}_step{CFG.predict_stride}"
           + ("_despeckled" if CFG.despeckle_cube else ""))
    upper_bound = len(cube_numbers_requested)

    # Streamed to disk (see L.CubeAccumulator) instead of accumulated as
    # Python lists -- a whole-survey cube can easily be tens of GB, and
    # list-of-arrays + np.stack needs roughly 2x that in RAM at the stack
    # step. Accumulators are created once the first line's shape is known.
    # Which per-class probability cubes to build, as {class_index: label}.
    # A "cube of class X" is simply that class's probability channel -- no
    # geometric post-processing anywhere in this path. Resolved by NAME
    # against THIS CHECKPOINT'S own class_names (see load_checkpoint), so a
    # name this checkpoint's scheme doesn't have is reported and skipped
    # rather than silently mapped to the wrong output channel.
    prob_cube_classes = {}
    for class_name in CFG.prob_cube_class_names:
        idx = L.resolve_class_indices(m["class_names"], [class_name])
        if idx:
            prob_cube_classes[idx[0]] = class_name.lower()
        else:
            print(f"  NOTE: {arch}'s checkpoint has no {class_name!r} class "
                  f"(it has {m['class_names']}) -- skipping its probability cube.")

    if CFG.predict_direction == "both":
        build_both_cube(arch, m, cube_numbers_requested, prob_cube_classes, tag)
    elif CFG.predict_direction.endswith("dir"):
        build_multi_cube(arch, m, cube_numbers_requested, prob_cube_classes, tag,
                         n_directions=int(CFG.predict_direction[:-3]))
    else:
        prob_accs = {}
        class_acc = None
        cube_numbers = []
        trace_xy_by_number = {}
        varying_axis_numbers_ref = None
        ref_n_samples_full, ref_z_start, ref_sample_interval = None, None, None

        with L.open_volume(CFG.predict_volume_path, CFG.iline_byte, CFG.xline_byte) as VOL:
            # Same 2.5D wiring as Cell 3: neighbours come from the volume being
            # predicted, with that survey's own line step.
            cube_cfg = (L.ensure_context_volume(m["cfg"], CFG.predict_axis, CFG.predict_volume_path,
                                                increment=CFG.predict_context_increment)[0]
                        if m["cfg"].use_25d else m["cfg"])
            cube_norm_stats = norm_stats_for(m, cube_cfg, CFG.predict_axis,
                                             cube_numbers_requested, VOL)

            def _build_cube_line(number):   # runs in the background thread (see L.prefetch_lines)
                ln = L.build_line_from_volume(
                    VOL, CFG.predict_axis, number, cube_cfg,
                    norm_stats=cube_norm_stats, line_index=m["line_index"])
                if ln is not None and CFG.mask_no_data_zones:
                    L.apply_no_data_mask_override(ln, **L.no_data_kwargs(CFG))
                return ln

            # This checkpoint's OWN minority set, not the configured scheme's --
            # the two only agree by coincidence if the schemes differ.
            _mop = L.default_min_object_pixels(m["cfg"], minority=m["minority"])

            def _finish_cube_line(number, ln, prob, pred):   # runs in the post-processing thread, in order
                for c, acc in prob_accs.items():
                    p = prob[c].copy()
                    p[~ln.roi_mask] = -1.0
                    acc.add(L.to_full_section(p, ln, fill_value=-1.0))

                pred_masked = pred.copy()
                pred_masked[~ln.roi_mask] = L.IGNORE_INDEX
                pred_clean = (L.clean_prediction(pred_masked, prob, _mop, classes=list(_mop.keys()))
                              if CFG.despeckle_cube else pred_masked)
                pred_export = pred_clean.astype(np.float32)
                pred_export[pred_clean == L.IGNORE_INDEX] = -1.0
                class_acc.add(L.to_full_section(pred_export, ln, fill_value=-1.0))

                cube_numbers.append(number)
                trace_xy_by_number[number] = ln.trace_xy

            t0_cube = time.time()
            with L.OrderedBackgroundWorker(CFG.background_postprocess) as post:
                for k, (number, ln) in enumerate(L.prefetch_lines(cube_numbers_requested, _build_cube_line,
                                                                  CFG.prefetch_lines)):
                    if ln is None:
                        print(f"  SKIPPING {CFG.predict_axis} {number} for cube: couldn't build it.")
                        continue
                    if class_acc is None:
                        L.require_real_context(ln, cube_cfg, " (first line of the cube)")
                    if varying_axis_numbers_ref is None:
                        varying_axis_numbers_ref = ln.varying_axis_numbers
                        ref_n_samples_full, ref_z_start = ln.n_samples_full, ln.z_start
                        ref_sample_interval = ln.sample_interval
                        shape_2d = (ref_n_samples_full, len(varying_axis_numbers_ref))
                        class_acc = L.CubeAccumulator(upper_bound, shape_2d, os.path.join(
                            CFG.predictions_3d_dir, f"_scratch_class_cube_{tag}.npy"))
                        for c, label in prob_cube_classes.items():
                            prob_accs[c] = L.CubeAccumulator(upper_bound, shape_2d, os.path.join(
                                CFG.predictions_3d_dir, f"_scratch_{label}_prob_cube_{tag}.npy"))
                    elif len(ln.varying_axis_numbers) != len(varying_axis_numbers_ref):
                        print(f"  SKIPPING {CFG.predict_axis} {number} for cube: {len(ln.varying_axis_numbers)} "
                              f"traces, expected {len(varying_axis_numbers_ref)} -- irregular survey width, "
                              f"can't stack into a rectangular cube.")
                        continue

                    prob, pred, _ = L.predict_line(m["model"], ln, m["cfg"].patch, m["cfg"].stride_infer,
                                                   DEVICE, m["n_classes"], class_bias=m["bias"],
                                                   mc_samples=m["cfg"].mc_samples,
                                                   mask_to_roi=False, infer_batch_size=CFG.infer_batch_size,
                                                   fp16=CFG.use_fp16)
                    post.submit(_finish_cube_line, number, ln, prob, pred)
                    report_progress(k + 1, len(cube_numbers_requested), f"{CFG.predict_axis}s",
                                    t0_cube, f"{CFG.predict_axis} {number}")

        if not cube_numbers:
            print("No lines built for the cube -- nothing to write.")
        else:
            print(f"\n{len(cube_numbers)}/{len(cube_numbers_requested)} requested lines built. "
                  f"Finalizing cube files...")
            # finalize() compacts the streamed scratch file and returns a
            # read-only memmap; export_volume_cube_segy streams from it trace by
            # trace, so the cube never has to fit in RAM. release() afterwards
            # drops the handle and deletes the scratch -- SEG-Y is the only
            # thing that survives.
            class_cube = class_acc.finalize()
            print(f"Cube shape (lines, samples, traces): {class_cube.shape}")

            prob_cubes = {c: acc.finalize() for c, acc in prob_accs.items()}

            written = []
            L.export_volume_cube_segy(
                os.path.join(CFG.predictions_3d_dir, f"class_cube_{tag}.sgy"),
                class_cube, CFG.predict_axis, cube_numbers, trace_xy_by_number,
                varying_axis_numbers_ref, ref_z_start, ref_sample_interval)
            written.append(f"class_cube_{tag}.sgy")
            for c, cube in prob_cubes.items():
                label = prob_cube_classes[c]
                L.export_volume_cube_segy(
                    os.path.join(CFG.predictions_3d_dir, f"{label}_prob_cube_{tag}.sgy"),
                    cube, CFG.predict_axis, cube_numbers, trace_xy_by_number,
                    varying_axis_numbers_ref, ref_z_start, ref_sample_interval)
                written.append(f"{label}_prob_cube_{tag}.sgy")

            # Drop THIS SCRIPT's own references before release() tries to delete
            # the scratch files. finalize() returned class_cube/prob_cubes as
            # separate variables here, distinct from the accumulator's internal
            # self.cube -- release() clears its own reference, but has no way to
            # reach into this script's namespace and clear these too. On Windows
            # a memory-mapped file stays locked as long as ANY reference to it
            # is alive, anywhere -- so as long as class_cube/prob_cubes still
            # exist here, no amount of retrying the delete would ever succeed;
            # the file is genuinely still in use, not just slow to release.
            # cube (the `for c, cube in prob_cubes.items():` loop variable above)
            # is ALSO still bound to whichever array was iterated last -- Python
            # for-loops don't scope their variable to the loop body -- so it
            # needs clearing too, or that one array alone would keep its file
            # locked even with prob_cubes itself emptied.
            del class_cube
            prob_cubes.clear()
            del prob_cubes
            cube = None
            gc.collect()

            class_acc.release()
            for acc in prob_accs.values():
                acc.release()

            print("Saved " + ", ".join(written) + " -- single 3D volumes, same geometry as "
                  "the source survey, ready to load into an interpretation package.")
            print(f"Class cube values are class indices "
                  f"({', '.join(f'{i}={n}' for i, n in enumerate(m['class_names']))}); "
                  f"-1 marks excluded/not-evaluated pixels.")
