# =============================================================================
#  train_segmentation.py
#
#  N-class, pixel-wise segmentation of 2D seismic sections, fully manually
#  painted -- no horizons, no zones, nothing defaulted automatically.
#
#  The class scheme (names, colours, which classes are "minority") is defined
#  in the CLASS SCHEME block in Cell 0 below. Nothing in this pipeline is
#  hardcoded to any particular set of classes.
#
#  Every pixel's class comes only from what was actually painted; unpainted
#  pixels are ignored in training, never assumed to be any particular class.
#
#  THIS SCRIPT ONLY TRAINS. It annotates, runs the leave-one-line-out k-fold
#  (which gives the class bias and every score, out-of-fold), trains the
#  final models on all annotated lines, QCs them and saves one checkpoint
#  per architecture. Applying a saved model to
#  new seismic (2D lines, a 3D volume, probability cubes, inline+crossline
#  combination) is done by predict_saved_model.py.
#
#  Folder layout expected:
#     <root>/TrainingSeismic/*.sgy      lines you will annotate and train on
#     <root>/3D_Seismic/*.sgy           3D volume(s) -- one or more surveys
#
#  2.5D context (neighboring lines stacked as extra input channels, see
#  CFG.use_25d) is read directly from these 3D volumes -- no separate folder
#  of pre-exported neighbor lines is needed. Volumes in 3D_Seismic/ are
#  auto-discovered (see L.auto_line_axes in the QUICK CONFIG section below),
#  with each 2D line assigned to whichever survey's real line range actually
#  contains it; survey_volumes picks which ones are used. Whole-cube
#  normalization (normalization="volume", the default) needs exactly one
#  survey volume.
#
#  This script runs straight through. Put it in the same folder as
#  seismic_seg_lib.py and run the whole file (F5 in Spyder, or
#  `python train_segmentation.py`).
#
#  It PAUSES at Cell 2: napari opens on each training line in turn, and
#  execution is halted until you close that window. Whatever you painted is
#  saved automatically, then the next line opens. After the last one, the
#  script continues on its own through training.
#
#     Cell 0  config (class scheme, paths, switches)
#     Cell 1  load training lines, build windows
#     Cell 2  annotate in napari   <-- BLOCKS until you close each window
#     Cell 3  datasets and split
#     Cell 3b leave-one-line-out k-fold (CFG.run_kfold), then the out-of-fold
#             evaluation: every line predicted by the fold model that never
#             saw it; this tunes the class bias and gives every score
#     Cell 4  amplitude baselines (the numbers to beat, one per target class)
#     Cell 5  train every architecture in CFG.archs on all annotated lines
#     Cell 6  save checkpoints (with the out-of-fold bias and scores),
#             compare the architectures, QC figures per line
#
#  Annotations are cached in
#  <out_dir>/annotations, so a second run skips the lines you already
#  painted (CFG.annotate_mode). To touch up a line later, set
#  annotate_mode="all"; to go straight to training, set it to "skip".
#
#  Cells still work individually with Ctrl+Enter if you prefer that.
# =============================================================================

#%% [Cell 0] Configuration
import os
import sys
import glob
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__ if "__file__" in dir() else ".")))
import seismic_seg_lib as L

np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# =============================================================================
#  CLASS SCHEME -- define your classes here. This is the ONLY place class
#  names, colours and indices are set; everything downstream (colormaps,
#  napari paint values, class weights, the selection metric, per-class
#  probability exports, the checkpoint's own record of what it was trained
#  on) is derived from it.
#
#  Per class:
#    name      unique, non-empty. Checkpoints record NAMES, so this is what
#              identifies a class across runs -- renaming a class makes an
#              existing checkpoint read as a different scheme.
#    color     hex, used for QC figures; a brightened version is used for
#              the napari paint layer automatically.
#    index     the network's output channel for this class. Must be
#              0..N-1, each exactly once. May be omitted, in which case
#              list order is used.
#    minority  True for classes that are rare by construction. This is the
#              set that drives ALL FOUR imbalance mechanisms: the
#              minority-F1 selection metric, patch oversampling, the Dice
#              loss term, and the tuned per-class logit bias. At least one
#              class must be flagged.
#    target    optional, at most one. The single class of primary interest.
#              Reported on its own (target_f1) alongside the pooled
#              minority F1, so a good pooled score cannot hide a weak
#              result on the class that actually matters. It must also be
#              minority. Defaults to the first minority class.
#
#  WHY MINORITY IS DECLARED BY HAND rather than inferred from pixel counts:
#  rarity in the painted data is not the same thing as importance. A class
#  can be under-painted simply because it is tedious to paint, and a class
#  can be genuinely rare without being what the model is judged on. An
#  automatic rule gets both cases wrong. Paint a couple of lines, then check
#  these flags against what Cell 1's paint summary actually reports.
#
#  CHANGING THE SCHEME INVALIDATES EXISTING CHECKPOINTS AND ANNOTATIONS.
#  Paint values are class index + 1, so inserting or reordering a class
#  silently reassigns every pixel already painted under the old order.
#  Append new classes at the END (highest index) to keep existing
#  annotations valid; reorder only if you intend to repaint.
# =============================================================================

# Example scheme -- rename the classes to your own (e.g. lithologies).
CLASS_SCHEME = [
    dict(name="Class 1", color="#D46A93", index=0),
    dict(name="Class 2", color="#A61C1C", index=1, minority=True),
    dict(name="Class 3", color="#E8B93B", index=2, minority=True, target=True),
    dict(name="Class 4", color="#4a6fa5", index=3),
    dict(name="Class 5", color="#7a9e5c", index=4),
    dict(name="Class 6", color="#5c4a42", index=5),
]

L.configure_classes(CLASS_SCHEME)

# =============================================================================
#  ALL ON/OFF SWITCHES -- every True/False in this script, in one place.
#  Everything else (paths, numeric knobs) is further down in QUICK CONFIG /
#  ADVANCED CONFIG. Grouped by which cell each one gates.
# =============================================================================

# --- Cell 3b: k-fold cross-validation ---------------------------------------
# Leave-one-line-out CV across annotated lines. Required by the default
# final_training="all_lines": its out-of-fold predictions tune the class
# bias and give every score (the fold models themselves aren't deployed).
# The k-fold mean minority F1 is stored in each saved checkpoint, and
# predict_saved_model.py picks the best model by it. Costs
# len(archs) x len(annotated lines) extra training runs.
run_kfold = True

# --- figures ------------------------------------------------------------------
show_figures = True

# --- scoring (Cells 3b, 6) ---------------------------------------------------
# Despeckle predictions before scoring them (minority-class objects smaller
# than min_object_pixels reassigned to their second most likely class). A
# rule-based post-processing step, so False by default: the k-fold scores,
# the score saved in each checkpoint (which predict_saved_model.py uses to
# pick the best architecture) and the QC figures are then the model's raw
# argmax, the same as predict_saved_model.py's despeckle_cube = False.
despeckle = False

# --- window construction (Cell 1) -------------------------------------------
# There are no horizons on this survey, so there is no zone/ROI geometry --
# the only thing left to decide is how much of the line is real data.
#
# True = detect no-data as STRAIGHT ROWS/COLUMNS at the edges, using
# row-wise / column-wise AGGREGATE variance -- not per-pixel, and not
# diagonal-capable, by deliberate choice. Excludes it from normalization,
# training, and prediction output (gets -1 in exported class/probability
# outputs, not a hallucinated class -- the model was never trained on
# blank padding) WITHOUT ever changing any array's shape.
#
# This project went through several rounds of increasingly sophisticated
# per-pixel detection (isotropic-spot filtering, border-touching,
# bridge-breaking, edge-anchored per-pixel runs) specifically trying to
# ALSO catch a diagonal no-data wedge (e.g. from a rotated-rectangle
# survey extracted into an axis-aligned bounding box) -- and each added
# layer of sophistication came with its own new false positive, the last
# one (a smoothing window blending real data into the detected edge)
# found on real, PAINTED data. This version deliberately gives up
# diagonal-wedge detection in exchange for being much simpler and far
# less prone to new edge cases: a straight row/column is either quiet as
# a whole or it isn't, with no per-pixel smoothing kernel that can
# straddle a true boundary and leak past it.
#
# This ALSO replaces the earlier separate auto_crop_dead_zones setting,
# which physically trimmed dead rows/columns off the array -- removed
# entirely, not just disabled: a napari annotation file is painted
# against one specific array shape, and if a line got cropped differently
# on a later run (different amount of detected dead space, or the
# setting toggled), the saved annotation could end up misaligned with the
# newly-built line -- surfaced as annotations appearing to silently
# disappear. This setting never changes any array's shape, so that whole
# class of bug can't happen here.
#
# OFF by default: on a survey you haven't characterised yet, silently
# discarding data is worse than carrying some dead space. Cell 1 prints
# exactly what this would exclude, so run once with it off, read the
# report, then enable it if the result looks right.
mask_no_data_zones = True

# Stacks neighboring lines (SAME axis only -- a crossline's neighbors are
# other crosslines, never inlines; see build_context_stack) as extra input
# channels, giving the model direct visibility into what's happening in the
# adjacent slice along the axis being predicted. This is the fix for
# cross-slice inconsistency (a crossline-predicted volume being noisy when
# re-sliced as inlines, or vice versa): each direction looks coherent in
# itself but flickers in the perpendicular view, and that flicker is exactly
# what same-axis neighbor context is meant to smooth out.
#
# REQUIRES A FULL RETRAIN, not just flipping this on for an existing
# checkpoint -- turning this on changes IN_CHANNELS (see below), which
# changes the shape of the model's first layer; an existing checkpoint's
# weights were sized for 1 channel and can't be loaded into a differently-
# shaped layer.
use_25d = True

# How many neighbors on EACH side to stack (radius=1 -> 3 total channels:
# neighbor, center, neighbor; radius=2 -> 5 channels, etc.). Start at 1 --
# it's the cheapest test of whether same-axis context helps at all before
# spending more channels/memory on a wider radius.
context_radius = 4

# line_axes is defined further down, right after
# iline_byte/xline_byte (which auto_line_axes depends on).

# --- training (Cell 5) -------------------------------------------------------
amp = True   # automatic mixed precision

# =============================================================================
#  QUICK CONFIG -- the things you'll actually change between runs.
#  Everything else lives in ADVANCED CONFIG below and is set-once-and-forget.
# =============================================================================

# Project folder: the folder this script is in (current folder if run without a file).
ROOT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# Where inline/crossline numbers live in trace headers. 189/193 is the
# SEG-Y rev1 standard and works for most files -- used as the default for
# auto_line_axes below. Only change this if a volume
# raises "unable to find sorting" (common on an extracted/re-exported
# subset volume). See that error message, or run
# L.diagnose_volume_geometry(path) directly on the offending file, before
# guessing.
iline_byte = 189
xline_byte = 193

# All 3D volumes training lines may come from -- training can span any
# number of surveys. Put every volume in ONE folder and auto_line_axes discovers them, reads each one's real inline/crossline
# range and native increment directly from its header, and builds the
# line_axes list below automatically -- no per-survey path or filename
# prefix to type or maintain. Add or remove a volume from this folder and
# the next run picks up the change.
#
# A 2D training line is assigned to a survey by which survey's real line
# range actually contains its number -- read from the header, not guessed
# from the filename -- and only when that's unambiguous; see
# parse_line_axis for exactly how ties and overlaps are handled. Filenames
# still need to contain the axis word and a number, e.g. "Inline_1814.sgy"
# or "Xline_2200.sgy" -- just no survey-specific prefix required.
volumes_dir = os.path.join(ROOT, "3D_Seismic")
# Which of the volumes in volumes_dir to use, by file name, e.g.
# ["survey.sgy"]. None = every volume in the folder.
survey_volumes = None
_volumes = L.discover_survey_volumes(volumes_dir, iline_byte, xline_byte)
if survey_volumes is not None:
    _wanted = {n.lower() for n in survey_volumes}
    _found = {os.path.basename(v["path"]).lower() for v in _volumes}
    if _wanted - _found:
        raise FileNotFoundError(f"survey_volumes {sorted(_wanted - _found)} not found (as valid 3D "
                                f"volumes) in {volumes_dir}.")
    _volumes = [v for v in _volumes if os.path.basename(v["path"]).lower() in _wanted]
    print(f"Using survey volume(s): {[os.path.basename(v['path']) for v in _volumes]}")
line_axes = L.build_line_axes_from_volumes(_volumes)

# Where the training lines come from:
#   "volume"  read each line straight out of the survey volume above (the
#             same one used for normalization, 2.5D context and prediction),
#             by the inline / crossline numbers below. Nothing to export, and
#             the model trains on exactly the data it later predicts on.
#   "folder"  the 2D SEG-Y exports in TrainingSeismic (the older way). An
#             export from another project can differ from the volume (e.g.
#             another vertical window), so "volume" is the safer choice.
# Either way a line is named <volume name>_Inline_<n> / _Xline_<n>, so
# existing annotations and fold models keep matching.
training_source = "volume"
# Line numbers of your annotated training lines (examples).
train_inlines = [1100, 1500, 1900]
train_xlines = [2100, 2500]

annotate_mode = "all"           # "auto" | "all" | "skip" -- see Cell 2
# Trained and compared back to back on the same split, loss and encoder; see
# Cell 5-6 (and Cell 3b for the k-fold comparison). Supported: "unet",
# "unetplusplus" (U-Net++; also accepts "unet++"), "deeplabv3plus". A
# misspelled name stops the run here, before any training. U-Net++ takes
# roughly 2x U-Net's training time and more GPU memory -- if it hits a CUDA
# out-of-memory error, lower batch_size (ADVANCED CONFIG).
archs = ["unet", "unetplusplus", "deeplabv3plus"]
archs = [L.canonical_arch(a) for a in archs]
epochs = 35
vertical_exaggeration = 2.0     # 1.0 = true scale; see Cell 0 helpers below

# How seismic is drawn in napari and in every figure. Display only -- no
# effect on training or predictions.
#   "gray"         black = negative, white = positive
#   "petrel"       Petrel's "Seismic (default)" colour table: pale cyan/blue =
#                  negative, grey = zero, brown/red/orange/yellow = positive
seismic_colormap = "petrel"
L.set_seismic_colormap(seismic_colormap)
# Colours span -limit..+limit in normalized amplitude (data is z-scored and
# clipped, so values rarely exceed ~3.5). Raise for LESS contrast, lower for
# more. In napari you can also drag the Seismic layer's contrast slider live.
seismic_display_limit = 3.0
L.set_seismic_display_limit(seismic_display_limit)

# =============================================================================
#  ADVANCED CONFIG -- rarely touched. Grouped by what it affects.
# =============================================================================

CFG = SimpleNamespace(
    # --- quick config, threaded through -- edit the variables above, not these
    iline_byte=iline_byte,
    xline_byte=xline_byte,
    annotate_mode=annotate_mode,
    archs=archs,
    run_kfold=run_kfold,
    epochs=epochs,
    show_figures=show_figures,
    despeckle=despeckle,
    vertical_exaggeration=vertical_exaggeration,

    # --- paths ----------------------------------------------------------------
    # No horizon_dir: this pipeline is horizon-free by design and nothing
    # in it reads horizons.
    training_source=training_source,
    train_inlines=train_inlines,
    train_xlines=train_xlines,
    train_dir=os.path.join(ROOT, "TrainingSeismic"),   # training_source="folder" only
    out_dir=os.path.join(ROOT, "segmentation_output"),
    annot_dir=os.path.join(ROOT, "segmentation_output", "annotations"),
    segy_ext=("*.sgy", "*.segy", "*.SGY", "*.SEGY"),

    # --- window construction ----------------------------------------------------
    # See the toggle block for mask_no_data_zones. threshold_ratio is the
    # fraction of peak row/column aggregate std below which a whole
    # row/column counts as "quiet" -- a straight-edged no-data band only,
    # not per-pixel and not diagonal-capable (see the toggle block for why
    # that's a deliberate choice, not a limitation nobody noticed).
    mask_no_data_zones=mask_no_data_zones,
    no_data_threshold_ratio=0.02,
    # Hard safety cap: if detection ever flags more than this fraction of a
    # line, that's implausible for genuine padding and masking is disabled
    # ENTIRELY for that line (with a printed warning) rather than risk
    # hiding a large block of real data. A rotated-rectangle survey
    # footprint extracted into an axis-aligned bounding box can genuinely
    # produce lines with well over a third no-data, so 0.35 is too low.
    # Still a real cap, not "off" -- if you see the warning fire again on a
    # line where the no-data region ISN'T what's actually shown as flat in
    # its own seismic panel, that's the signal to lower this back down.
    max_no_data_fraction=0.6,

    # margin is extra rows/columns kept excluded beyond each detected
    # straight edge run, as a safety buffer right at the boundary.
    no_data_margin=3,
    # Top edge, trace by trace ("trace"; "rows" = whole quiet rows only, as
    # before): each trace is masked from its first sample down to where its
    # local RMS energy (window samples) first exceeds threshold x the line's
    # 99th percentile of |amplitude|, keeping margin samples above that as
    # data. Removes the water column above a dipping seafloor, which whole
    # rows can't. Only from the top (from the sides, a dim body could
    # look like no-data).
    no_data_top="trace",
    no_data_top_threshold=0.10,
    no_data_top_window=3,
    no_data_top_margin=1,
    no_data_top_median=5,

    # --- 2.5D context -- see toggle block
    use_25d=use_25d,
    context_radius=context_radius,
    line_axes=line_axes,

    # --- preprocessing --------------------------------------------------------
    # Normalization: clipped z-score (clip at clip_percentile of |amplitude|,
    # no-data excluded). normalization="line": statistics from each line on
    # its own. "volume": ONE set of statistics from inlines spread evenly
    # over the whole survey volume (L.volume_norm_stats, cached), used for
    # training, k-fold, scoring and prediction alike, so the same amplitude
    # means the same input everywhere and doesn't depend on what geology a
    # line happens to contain. Saved in the checkpoint (norm_stats).
    # "volume" is the physically simpler method to report; compare both on
    # your data.
    clip_percentile=99.0,
    normalization="volume",
    norm_stats=None,            # set at run time in "volume" mode; don't edit

    # --- annotation -----------------------------------------------------------
    brush_size=4,

    # --- patching ---------------------------------------------------------------
    # Labeling is fully manual (see Cell 2): a pixel is labeled only if
    # painted, for any configured class. min_label_frac is the minimum
    # fraction of a patch that must be PAINTED to keep that patch -- with
    # sparse annotation this needs to be small, or most of the section will
    # fail the filter.
    # patch: the tile size for validation and prediction (saved in the
    # checkpoint, so predict_saved_model.py uses it too). Multiple of 32.
    patch=320,
    # Training patch sizes. None = just `patch`. Several, e.g. [192, 256, 320]:
    # every batch is one size, sizes mixed in random order, the batch size
    # shrinks with the patch so each batch has about the same pixel count --
    # an epoch takes about as long as a single-size epoch at the smallest
    # size. Set `patch` to the largest one so prediction gets the widest view.
    train_patch_sizes=[192, 256, 320],
    stride_train=48,            # for the smallest training size; scales with the size
    # Tile step for validation and the out-of-fold scores (predict_line).
    # None = half the tile (`patch`), the same step predict_saved_model.py
    # uses (tile_step_fraction=0.5), so the scores describe the model the way
    # prediction runs it. The 2026-11-25 and earlier runs used 48.
    stride_infer=None,
    min_label_frac=0.05,
    pos_oversample=6,           # repeat patches containing any minority-class pixel
    # Random rotation of every training patch, uniform in +/- this many
    # degrees (0 = off). Shows the model more dips than the painted lines
    # contain (folded layers, steep flanks). Labels are rotated
    # without blending; corners brought in from outside the patch are ignored.
    augment_rotation_deg=15,
    # Random gain on every training patch (plus noise, std 0.03). Default
    # +/-10%, uniform. augment_gain_log=True draws uniformly in log(gain), for
    # wide ranges such as (0.6, 1.6) that cover the real amplitude spread
    # between lines when normalization="volume".
    augment_gain_range=(0.9, 1.1),
    augment_gain_log=False,
    # Ignore band along painted contacts, in pixels on each side (0 = off):
    # the loss doesn't judge exactly where a hard-to-paint boundary was drawn.
    # Training only -- validation and all scores use the full paint. Keep it
    # well below half the thickness of your thinnest painted class.
    boundary_ignore_px=0,
    boundary_ignore_pairs=[("Class 3", "Class 1")],

    # --- split ------------------------------------------------------------------
    split_mode="line",          # "line" (needs >=2 annotated lines) | "trace"
    # Hold-out line (name or index). None = picked by k-fold if it ran,
    # otherwise val_line_without_kfold below.
    val_line=None,
    # Hold-out line when k-fold doesn't run. Must have every minority class
    # painted: a hold-out with no Class 3 paint scores Class 3 F1 = 0 no
    # matter what, so early stopping and bias tuning can't see that class.
    val_line_without_kfold=None,
    val_trace_fraction=0.25,
    buffer_traces=None,         # default = patch

    # --- k-fold cross-validation (see Cell 3b) -----------------------------------
    # Only for kfold_training="early_stop" (below). In the default "fixed"
    # mode every fold trains final_epochs with swa_epochs, like the final model.
    kfold_epochs=None,        # None = use CFG.epochs; set lower for cheaper folds
    kfold_patience=None,      # None = use CFG.patience
    # Load a fold's saved model (checkpoints/kfold_checkpoints/) instead of
    # training it again. A fold is retrained if any annotation was saved
    # after its model, or if it was trained with different settings (each
    # fold file records them: preprocessing, patches, augmentation, loss,
    # epochs, classes...; L.fold_settings). Fold files saved before
    # 2026-11-27 record none and are always retrained.
    kfold_reuse_checkpoints=True,

    # --- final model (Cells 5-6) -------------------------------------------------
    # "all_lines": needs run_kfold=True. The final model trains on EVERY
    #     annotated line for final_epochs (no hold-out, no early stopping),
    #     averaging the weights of the last swa_epochs epochs. Its class bias
    #     is tuned, and it is scored, out-of-fold: each line predicted by the
    #     k-fold model that never saw it, all lines pooled. The k-fold curves
    #     (2026-11-25) are flat after epoch ~2, so the exact epoch count
    #     matters little; 15 sits well inside the flat part.
    # "holdout": the older way -- train on all lines but one, early-stop and
    #     tune the bias on that line (val_line / val_line_without_kfold).
    final_training="all_lines",
    final_epochs=15,
    swa_epochs=5,
    # How each k-fold model trains. "fixed" = exactly like the final model
    # (final_epochs, swa_epochs, never looking at its held-out line), so the
    # out-of-fold scores estimate that recipe with no epoch picked on the
    # test line. "early_stop" = up to `epochs`, keeping the epoch that
    # scores best on the held-out line (the 2026-11-25 run; slightly
    # optimistic). Fold models from one mode are not valid for the other:
    # use a separate out_dir, or kfold_reuse_checkpoints=False.
    kfold_training="fixed",
    # Tolerance (pixels) for the boundary-tolerant F1 reported next to the
    # strict F1: a predicted pixel counts as right if a painted pixel of the
    # same class is within this distance, and the other way round. 0 = strict.
    tolerance_px=2,

    # --- model / training ---------------------------------------------------------
    # "minority_f1" = mean F1 over the classes flagged minority=True in
    # CLASS_SCHEME. "target_f1" = the single class flagged target=True,
    # alone -- use that if you want checkpoint selection driven purely by
    # that one class. Both are printed either way.
    selection_metric="minority_f1",
    encoder="resnet34",
    batch_size=128,
    # Keep this at 0 on Windows. A worker (num_workers > 0) is a fresh Python
    # process, and on Windows it re-runs THIS SCRIPT from the top to set
    # itself up -- class scheme, volume discovery, line preparation and even
    # napari annotation all start again inside every worker. Making that safe
    # would need the whole script wrapped in `if __name__ == "__main__":`,
    # which doesn't fit Spyder's cell-by-cell workflow. It isn't needed
    # anyway: the slow part of data loading was the noise augmentation, which
    # now runs on the GPU (see amplitude_augment in seismic_seg_lib), so the     
    # main process can keep the GPU fed on its own.
    num_workers=0,
    # Batches prepared ahead in a background THREAD while the GPU trains on
    # the current one (no worker processes, so the problem above doesn't
    # apply). ~25% faster training measured; 0 = off.
    prefetch_batches=3,
    # GPU speed only (BACKLOG P9). Measured 2026-11-26 on this U-Net, 9-channel
    # 2.5D input, AMP, RTX 4000 Ada: cudnn_benchmark no measurable gain
    # (327 -> 321 ms/batch); channels_last 2.7x SLOWER (886 ms/batch). Keep off.
    cudnn_benchmark=False,
    channels_last=False,
    lr_encoder=1e-4,
    lr_decoder=1e-3,
    weight_decay=1e-4,
    dice_weight=1.0,            # soft Dice on the minority classes only
    # Spatial dropout after every U-Net / U-Net++ decoder block. smp builds
    # those two with NO dropout at all, so without this their MC-dropout
    # passes (mc_samples) are all identical and their uncertainty map is
    # zero. DeepLabv3+ is unaffected (it already has dropout 0.5 in ASPP).
    # Recorded in the checkpoint, so prediction rebuilds the same network.
    # 0.2 is a moderate rate for several layers; 0 turns it off.
    decoder_dropout=0.2,
    amp=amp,
    patience=20,

    # --- inference --------------------------------------------------------------
    mc_samples=15,
    # Tiles per forward call in predict_line -- purely a GPU speed knob, has
    # NO effect on predictions (batching doesn't change a forward pass's
    # output, only how many tiles go through at once). Raise it if Task
    # Manager shows GPU at 100% with lots of spare VRAM; lower it if you hit
    # a CUDA out-of-memory error.
    infer_batch_size=128,
    # Despeckling: predicted blobs of a MINORITY class smaller than this are
    # reassigned to the model's own runner-up class at each pixel. Majority
    # classes are never despeckled -- they have plenty of training signal and
    # large contiguous extents, so a small-island rule there removes real
    # detail rather than noise.
    #
    # A scalar applies to every minority class. A dict {class_index: int}
    # sets per-class thresholds, which matters when minority classes have
    # very different natural sizes. Use L.suggest_min_object_pixels(LINES)
    # after annotating to derive these from your own painted data.
    min_object_pixels=30,
)
# Per-run overrides, e.g. for unattended series of experiments:
# a JSON object of CFG fields in the SEG_CFG_OVERRIDES environment variable.
# Lists in JSON become Python lists; pairs like boundary_ignore_pairs come in
# as lists of 2-element lists, which works the same.
if os.environ.get("SEG_CFG_OVERRIDES"):
    import json
    _ov = json.loads(os.environ["SEG_CFG_OVERRIDES"])
    _unknown = [k for k in _ov if not hasattr(CFG, k)]
    if _unknown:
        raise ValueError(f"SEG_CFG_OVERRIDES: unknown CFG field(s) {_unknown}")
    for _k, _v in _ov.items():
        setattr(CFG, _k, _v)
    if "archs" in _ov:
        CFG.archs = [L.canonical_arch(a) for a in CFG.archs]
    print(f"CFG overrides from SEG_CFG_OVERRIDES: {_ov}")

if CFG.buffer_traces is None:
    CFG.buffer_traces = CFG.patch
if CFG.stride_infer is None:
    CFG.stride_infer = CFG.patch // 2
L.train_patch_sizes(CFG)   # validates every size is a multiple of 32
L.configure_gpu_speed(CFG.cudnn_benchmark, CFG.channels_last)
if CFG.final_training not in ("all_lines", "holdout"):
    raise ValueError(f"final_training must be 'all_lines' or 'holdout', got {CFG.final_training!r}")
if CFG.final_training == "all_lines" and not CFG.run_kfold:
    raise ValueError("final_training='all_lines' needs run_kfold=True: the class bias and the "
                     "scores come from the k-fold models. Set run_kfold=True (with "
                     "kfold_reuse_checkpoints=True it reuses saved fold models), or use "
                     "final_training='holdout'.")
FINAL_ALL_LINES = CFG.final_training == "all_lines"
L.PREFETCH_BATCHES = CFG.prefetch_batches

# --- output subfolders -------------------------------------------------------
# CFG.out_dir is now just the root; everything actually gets written into one
# of these. checkpoint_dir holds kfold_checkpoints/ too (nested inside, not a
# sibling) since it's the same category -- "the model" -- just two save
# points. annot_dir (annotations) is deliberately NOT reorganized here: it's
# source data you created, not a generated output, so it stays exactly where
# it already was.
CFG.checkpoint_dir = os.path.join(CFG.out_dir, "checkpoints")
CFG.figures_dir = os.path.join(CFG.out_dir, "figures")

os.makedirs(CFG.out_dir, exist_ok=True)
os.makedirs(CFG.annot_dir, exist_ok=True)
os.makedirs(CFG.checkpoint_dir, exist_ok=True)
os.makedirs(CFG.figures_dir, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

if CFG.training_source not in ("volume", "folder"):
    raise ValueError(f"training_source must be 'volume' or 'folder', got {CFG.training_source!r}")

LINE_INDEX = None
if CFG.use_25d:
    if CFG.training_source == "volume":
        # Every neighbour is read from the volume too (an empty index makes
        # build_context_stack skip the exported files), so no channel can come
        # from a differently processed export.
        LINE_INDEX = {}
    else:
        # Only scans for pre-exported neighbor files as a shortcut; every axis
        # in CFG.line_axes also has its own 3D volume configured, so any
        # neighbor not found here is still read live from that volume (see
        # build_context_stack / _find_neighbor_array) -- no folder is required.
        LINE_INDEX = L.build_line_index(
            [CFG.train_dir],
            CFG.line_axes, CFG.segy_ext)
    IN_CHANNELS = 2 * CFG.context_radius + 1
    print(f"2.5D enabled: {IN_CHANNELS} input channels (radius={CFG.context_radius})")
else:
    IN_CHANNELS = 1

plt.ion()   # figures must not block the run


def show_fig(fig, filename):
    """Save a figure and display it without halting execution."""
    fig.tight_layout()
    fig.savefig(os.path.join(CFG.figures_dir, filename), dpi=150)
    if CFG.show_figures:
        plt.show(block=False)
        plt.pause(0.5)
    else:
        plt.close(fig)


def aspect_for(ln):
    """matplotlib `aspect` for this line at CFG.vertical_exaggeration."""
    return L.display_aspect(ln, CFG.vertical_exaggeration)


def list_segy(folder):
    files = []
    for pat in CFG.segy_ext:
        files.extend(glob.glob(os.path.join(folder, pat)))
    return sorted(set(files))


#%% [Cell 1] Load training lines
NORM_STATS = None
if CFG.normalization == "volume":
    if len(_volumes) != 1:
        raise ValueError(f"normalization='volume' needs exactly one survey volume (one set of "
                         f"statistics); {len(_volumes)} are in use. Set survey_volumes to one.")
    NORM_STATS = L.volume_norm_stats(_volumes[0]["path"], CFG, iline_byte, xline_byte,
                                     cache_dir=os.path.join(ROOT, "segmentation_output", "norm_stats"))
    CFG.norm_stats = list(NORM_STATS)   # saved in every checkpoint (cfg_snapshot)
elif CFG.normalization != "line":
    raise ValueError(f"normalization must be 'line' or 'volume', got {CFG.normalization!r}")

def _restore_annotation(ln):
    if L.load_annotation(CFG.annot_dir, ln):
        painted = {n: s["total"] for n, s in ln.paint_summary().items()
                  if not n.startswith("_") and s["total"]}
        print(f"    restored previous annotation: {painted}")


LINES = []
if CFG.training_source == "volume":
    if len(_volumes) != 1:
        raise ValueError(f"training_source='volume' needs exactly one survey volume; "
                         f"{len(_volumes)} are in use. Set survey_volumes to one.")
    _vol_path = _volumes[0]["path"]
    _stem = os.path.splitext(os.path.basename(_vol_path))[0]
    _wanted = ([("inline", "Inline", n) for n in CFG.train_inlines] +
               [("crossline", "Xline", n) for n in CFG.train_xlines])
    print(f"Preparing {len(_wanted)} training line(s) from {os.path.basename(_vol_path)}:")
    with L.open_volume(_vol_path, iline_byte, xline_byte) as _VOL:
        for _axis, _word, _n in _wanted:
            # The copy records which volume is being read, so 2.5D picks this
            # volume's axis entry and native line step.
            _cfg = (L.ensure_context_volume(CFG, _axis, _vol_path, verbose=False)[0]
                    if CFG.use_25d else CFG)
            ln = L.build_line_from_volume(_VOL, _axis, int(_n), _cfg, norm_stats=NORM_STATS,
                                          line_index=LINE_INDEX)
            if ln is None:
                raise ValueError(f"{_axis} {_n} is not in {os.path.basename(_vol_path)} -- check "
                                 f"train_inlines / train_xlines.")
            ln.name = f"{_stem}_{_word}_{_n}"   # same name as the old exports' file names
            print(f"    -> {ln.name}")
            _restore_annotation(ln)
            LINES.append(ln)
else:
    train_files = list_segy(CFG.train_dir)
    if not train_files:
        raise FileNotFoundError(f"No SEG-Y files in {CFG.train_dir}")
    print(f"Preparing {len(train_files)} training line(s):")
    for fp in train_files:
        ln = L.prepare_line(fp, CFG, line_index=LINE_INDEX, norm_stats=NORM_STATS)
        if ln is None:
            continue
        _restore_annotation(ln)
        LINES.append(ln)

if not LINES:
    raise RuntimeError("No usable training lines -- check train_inlines / train_xlines "
                       "(training_source='volume') or CFG.train_dir (training_source='folder').")
print(f"\n{len(LINES)} line(s) ready: {[ln.name for ln in LINES]}")


#%% [Cell 2] Annotate in napari -- EXECUTION PAUSES HERE
#
#   For each line, a napari window opens and the script stops. In the viewer:
#     - the 'Classes' labels layer is already selected, in paint mode
#     - paint values are class index + 1 (napari reserves 0 for unpainted),
#       so class 0 paints as 1, class 1 as 2, and so on; 0 = erase. The
#       exact legend for YOUR scheme is printed in the console for each line.
#     - the brush starts on the configured TARGET class
#     - CLOSE THE WINDOW when done. The annotation saves and the next line
#       opens; after the last one the script carries on by itself.
#
#   WHERE CLASSES MEET, THE BOUNDARY IS YOURS TO DRAW, BY EYE. There are no
#   horizons here and no geometric rule doing it for you -- a class means
#   exactly and only what you paint. Before the first line, write down your
#   criteria for each class, especially for any pair that grades into one
#   another, then apply them consistently.
#
#   Consistency between lines matters more than which rule you pick. An
#   inconsistent rule teaches the network contradictions, and shows up as a
#   low F1 on the affected class that no amount of training will fix.
#
#   Nothing defaults automatically: paint EVERY class you want the model to
#   learn, including the abundant background ones -- not just the
#   interesting ones. A class with zero paint across all training lines
#   cannot be learned; Cell 3 raises an error naming it if so.
#
#   Paint each feature as a band roughly as thick as the event itself, not a
#   one-pixel centre line -- the network is trained per-pixel, and a thin
#   label against a thick event teaches it that most of the event is
#   unlabeled.

if CFG.annotate_mode == "skip":
    todo = []
    print("annotate_mode='skip' -- using saved annotations only.")
elif CFG.annotate_mode == "all":
    todo = list(LINES)
else:
    def _missing_classes(ln):
        return [n for n, s in ln.paint_summary().items()
               if not n.startswith("_") and s["total"] == 0]

    todo = [ln for ln in LINES if _missing_classes(ln)]
    done = len(LINES) - len(todo)
    if done and not todo:
        print(f"All {done} training line(s) already have every class painted (loaded from "
              f"{CFG.annot_dir}) -- SKIPPING napari entirely and going straight to training. "
              f"This is expected on a rerun: annotations persist on disk regardless of kernel "
              f"restarts. Set annotate_mode='all' if you want to open napari anyway (e.g. to "
              f"add more paint, fix a mistake, or extend coverage).")
    elif done:
        print(f"{done} line(s) have all {L.N_CLASSES} classes painted; opening the remaining "
              f"{len(todo)} that are missing at least one class. Set annotate_mode='all' to "
              f"revisit every line regardless.")
    for ln in todo:
        m = _missing_classes(ln)
        if m and any(ln.paint_summary()[n]["total"] for n in L.CLASS_NAMES if n not in m):
            print(f"  {ln.name}: reopening -- missing {m} (other classes already painted)")

for k, ln in enumerate(todo, start=1):
    print(f"\n{'=' * 70}\n  LINE {k}/{len(todo)}")
    L.annotate_line(ln, CFG.annot_dir, brush_size=CFG.brush_size,
                    vertical_exaggeration=CFG.vertical_exaggeration)

print(f"\n{'=' * 70}\nAnnotation status (painted pixel counts per class):")
for i, ln in enumerate(LINES):
    summary = ln.paint_summary()
    counts = {n: s["total"] for n, s in summary.items() if not n.startswith("_")}
    missing = [n for n, v in counts.items() if v == 0]
    flag = f"   <-- missing: {missing}" if missing else ""
    print(f"  [{i}] {ln.name:<38s} {counts}{flag}")
    print(f"      painted {summary['_painted_total']['pct_of_window']:.2f}% of the window "
          f"(everything unpainted is IGNORED, not defaulted)")

# Per-line MINORITY class balance. A line whose distribution is wildly
# different from the others usually means the painting rule drifted, not
# that the data changed -- this is the number to watch for consistency
# between lines, especially where two classes grade into one another.
print("\nMinority-class pixel counts per line (watch for inconsistent painting):")
_minority_names = [L.CLASS_NAMES[c] for c in L.MINORITY_CLASSES]
for ln in LINES:
    s_ = ln.paint_summary()
    counts = {n: s_[n]["total"] for n in _minority_names if n in s_}
    if any(counts.values()):
        parts = "  ".join(f"{n}={v:>8d}" for n, v in counts.items())
        total = max(sum(counts.values()), 1)
        shares = "  ".join(f"{n}:{v / total:.2f}" for n, v in counts.items())
        print(f"  {ln.name:<38s} {parts}   share: {shares}")

# Full-line painted-label QC: seismic + your actual paint, across EVERY trace,
# with the SAME colors used everywhere else in this script. This is the plot
# to check against what you saw in napari.
for ln in LINES:
    if not ln.annot.any():
        continue
    truth = ln.labels()
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    axes[0].imshow(ln.seismic, aspect=aspect_for(ln), **L.seismic_imshow_kw())
    axes[0].set_title(f"{ln.name} -- full line, seismic")
    L.imshow_classes(axes[1], truth, roi_mask=ln.roi_mask, aspect=aspect_for(ln))
    axes[1].set_title("full line, painted labels (blank = unpainted, not defaulted)")
    for a in axes:
        a.set_ylabel("Sample")
    axes[1].set_xlabel("Trace  (real trace numbers, matches napari)")
    show_fig(fig, f"paint_check_{ln.name}_full_line.png")


#%% [Cell 2b] Diagnostic: what does min_object_pixels=30 actually mean for
#   YOUR painted data? (optional, informational only -- does not change
#   CFG.min_object_pixels itself; that's still set by hand in Cell 0)
#
#   Prints the real connected-component size distribution for EVERY class,
#   not just the minority ones, from what's actually painted so far.
#   Majority classes are included deliberately even though clean_prediction
#   never despeckles them: it tells you what a genuinely small component of
#   those classes looks like, and it is where a stray brush mark in a
#   majority class would otherwise go unnoticed.
#
#   Components smaller than CFG.brush_size are excluded from the analysis
#   first -- any deliberate touch of the paint brush, however brief, should
#   rasterize to roughly that many connected pixels, so anything smaller is
#   far more likely an accidental stray mark (an imprecise click, or an
#   erase-boundary remainder) than real painted geology. This is a
#   heuristic, not a certainty -- the printed "excluded" count tells you
#   exactly how many got dropped and why, so you can sanity-check it's a
#   plausible fraction rather than trusting it blindly.
#
#   READ THIS BEFORE CHANGING min_object_pixels FROM THE SUGGESTED NUMBER:
#   a small painted component is NOT automatically noise. Real features can
#   be genuinely thin or fragmented, and an interpreter deliberately
#   painting a tiny one is recording something real. The "suggested" value
#   is a percentile of what's already painted, which can land ABOVE some
#   genuinely real small components if there are only a few of them relative
#   to everything else -- check the printed "min" against "suggested" for
#   your TARGET class especially; if min is noticeably below suggested,
#   that's a real feature smaller than the suggested threshold would keep.
#   A bimodal distribution (a cluster of tiny components far below a cluster
#   of real ones) means a single percentile isn't the right tool at all --
#   look for where the real gap between "noise" and "real" actually sits.
annotated_so_far = [ln for ln in LINES if ln.annot.any()]
if annotated_so_far:
    print(f"Component size distribution from {len(annotated_so_far)} annotated line(s) "
          f"(excluding components smaller than CFG.brush_size={CFG.brush_size}px as "
          f"probable stray marks):")
    L.suggest_min_object_pixels(annotated_so_far, classes=list(range(L.N_CLASSES)),
                                min_plausible_size=CFG.brush_size)
else:
    print("Nothing painted yet -- run Cell 2 first.")


#%% [Cell 2c] Diagnostic: WHERE are the probable stray marks? (optional)
#
#   Cell 2b's percentages can't tell you whether a single suspicious-looking
#   painted component is real or a stray brush mark -- only that it's small.
#   This lists each one's exact (trace, sample) location, in the same
#   coordinates as the paint_check_*.png plots and napari itself, so you
#   can jump straight to it and check directly rather than guess from
#   aggregate numbers. Read-only -- doesn't change any annotation.
if annotated_so_far:
    L.list_stray_components(annotated_so_far, classes=list(range(L.N_CLASSES)),
                            min_plausible_size=CFG.brush_size)
else:
    print("Nothing painted yet -- run Cell 2 first.")


#%% [Cell 3] Build datasets and the train/validation split
annotated = [ln for ln in LINES if ln.annot.any()]
if not annotated:
    raise RuntimeError("Nothing annotated yet. Go back to Cell 2.")
print(f"Using {len(annotated)} annotated line(s).")


#%% [Cell 3b] K-fold cross-validation across lines (optional, opt-in, slow)
#
#   Leave-one-line-out: each annotated line held out exactly once, for each
#   architecture in CFG.archs. Trains len(CFG.archs) * len(annotated) models
#   from scratch, so it's off by default -- turn it on with CFG.run_kfold once
#   you have >=2 annotated lines and want a real generalization estimate
#   instead of trusting a single split.
#
#   This does NOT produce the checkpoint you deploy -- that still comes from
#   Cell 5/6 below, unchanged. Use this to decide WHICH architecture to trust,
#   then let Cell 5/6 train that architecture (or all of them, for one more
#   comparison) on the single split as before.

KFOLD_RESULTS = None   # reset every run, so a stale result from an earlier run is never reused
OOF = None             # out-of-fold evaluation (final_training="all_lines")
if CFG.run_kfold:
    if len(annotated) < 2:
        if FINAL_ALL_LINES:
            raise RuntimeError(f"final_training='all_lines' needs k-fold, and k-fold needs at "
                               f"least 2 annotated lines ({len(annotated)} now).")
        print(f"CFG.run_kfold=True but only {len(annotated)} line(s) annotated -- "
              f"k-fold needs at least 2. Skipping; annotate another line first.")
    else:
        print(f"Running leave-one-line-out CV: {len(CFG.archs)} arch(s) x "
              f"{len(annotated)} fold(s) = {len(CFG.archs) * len(annotated)} fold model(s)"
              + (" (saved ones reused where still valid)." if CFG.kfold_reuse_checkpoints else "."))
        KFOLD_RESULTS = L.run_kfold_cv(
            annotated, CFG, DEVICE, IN_CHANNELS, CFG.checkpoint_dir, archs=CFG.archs,
            epochs=CFG.kfold_epochs, patience=CFG.kfold_patience,
            reuse_checkpoints=CFG.kfold_reuse_checkpoints, annot_dir=CFG.annot_dir,
            collect_oof=FINAL_ALL_LINES, training=CFG.kfold_training,
            fixed_epochs=CFG.final_epochs, swa_epochs=CFG.swa_epochs)

        print(f"\n{'=' * 70}\nK-FOLD SUMMARY (leave-one-line-out, {len(annotated)} fold(s))")
        print(f"{'architecture':<16} {'mean minority F1':>18} {'std':>8}   per-fold")
        for arch, r in KFOLD_RESULTS.items():
            per_fold = [f"{f['metrics']['minority_f1']:.3f}" for f in r["folds"]]
            print(f"{arch:<16} {r['mean_minority_f1']:18.4f} {r['std_minority_f1']:8.4f}   "
                  f"{per_fold}")
        for arch, r in KFOLD_RESULTS.items():
            if r["mean_per_class_f1"] is not None:
                print(f"\n{arch} per-class F1 (mean +/- std across the folds where the class "
                      f"is painted on the held-out line):")
                for k, name in enumerate(L.CLASS_NAMES):
                    print(f"  {name:<20} {r['mean_per_class_f1'][k]:.4f} "
                          f"+/- {r['std_per_class_f1'][k]:.4f}   "
                          f"({r['n_folds_per_class'][k]} folds)")

        # Bar chart: mean minority F1 per architecture, with fold spread shown
        # as error bars (std), plus every individual fold as a scatter point
        # so you can see whether one bad line is dragging the mean down.
        fig, ax = plt.subplots(figsize=(max(5, 2.5 * len(KFOLD_RESULTS)), 5))
        archs_list = list(KFOLD_RESULTS.keys())
        means = [KFOLD_RESULTS[a]["mean_minority_f1"] for a in archs_list]
        stds = [KFOLD_RESULTS[a]["std_minority_f1"] for a in archs_list]
        ax.bar(archs_list, means, yerr=stds, capsize=6, alpha=0.7, color="#4a6fa5")
        for i, a in enumerate(archs_list):
            fold_vals = [f["metrics"]["minority_f1"] for f in KFOLD_RESULTS[a]["folds"]]
            ax.scatter([i] * len(fold_vals), fold_vals, color="black", zorder=5, s=25,
                      label="individual folds" if i == 0 else None)
        ax.set_ylabel("Minority F1 (mean over minority classes)")
        ax.set_title(f"Leave-one-line-out CV, {len(annotated)} fold(s)")
        ax.legend()
        ax.grid(alpha=.3, axis="y")
        show_fig(fig, "kfold_summary.png")

        best_kfold_arch = max(KFOLD_RESULTS, key=lambda a: KFOLD_RESULTS[a]["mean_minority_f1"])
        print(f"\nBest architecture by k-fold mean minority F1: {best_kfold_arch} "
              f"({KFOLD_RESULTS[best_kfold_arch]['mean_minority_f1']:.4f} "
              f"+/- {KFOLD_RESULTS[best_kfold_arch]['std_minority_f1']:.4f})")
        if FINAL_ALL_LINES:
            print(f"\nOut-of-fold evaluation: every line predicted by the fold model that "
                  f"never saw it; class bias tuned on all lines pooled.")
            OOF = L.evaluate_out_of_fold(annotated, KFOLD_RESULTS, CFG, DEVICE, IN_CHANNELS,
                                         archs=CFG.archs, tol=CFG.tolerance_px,
                                         despeckle=CFG.despeckle)
        else:
            print("This is an assessment, not a deployable model -- Cells 5/6 below train "
                  "and save the checkpoint.")

if FINAL_ALL_LINES:
    # No hold-out: the final model learns from every annotated line. Its
    # bias and scores come from the out-of-fold evaluation above.
    train_lines, val_lines = list(annotated), []
    print(f"\nFinal training on all {len(train_lines)} annotated lines "
          f"({CFG.final_epochs} epochs, no hold-out).")
elif CFG.split_mode == "line" and len(annotated) >= 2:
    _kfold_results = KFOLD_RESULTS   # None unless CFG.run_kfold actually ran this time
    if CFG.val_line is not None:
        vi = (CFG.val_line if isinstance(CFG.val_line, int)
             else [ln.name for ln in annotated].index(CFG.val_line))
        pick_note = "explicitly set via CFG.val_line"
    elif (_kfold_results and best_kfold_arch in _kfold_results
         and _kfold_results[best_kfold_arch]["folds"]):
        # Pick the line whose fold scored HIGHEST for the k-fold winning
        # architecture -- not "most representative" or "hardest", the
        # actual best-scoring one, as requested. This is a real, data-driven
        # pick instead of alphabetical accident, using evidence you already
        # have (k-fold just ran) rather than guessing.
        best_fold = max(_kfold_results[best_kfold_arch]["folds"],
                        key=lambda f: f["metrics"]["minority_f1"])
        vi = [ln.name for ln in annotated].index(best_fold["held_out"])
        pick_note = (f"best-scoring k-fold hold-out for {best_kfold_arch} "
                    f"(minority F1 {best_fold['metrics']['minority_f1']:.4f})")
    else:
        _names = [ln.name for ln in annotated]
        if CFG.val_line_without_kfold not in _names:
            raise ValueError(f"val_line_without_kfold={CFG.val_line_without_kfold!r} is not among the "
                             f"annotated lines: {_names}")
        vi = _names.index(CFG.val_line_without_kfold)
        pick_note = "CFG.val_line_without_kfold (no k-fold results this run)"
    _missing_val = [L.CLASS_NAMES[c] for c in L.MINORITY_CLASSES
                    if not (annotated[vi].labels() == c).any()]
    if _missing_val:
        print(f"WARNING: hold-out line {annotated[vi].name} has no {_missing_val} paint -- their "
              f"F1 on it is 0 whatever the model does, so early stopping and bias tuning can't "
              f"see those classes. Pick a hold-out line where they're painted.")
    val_lines = [annotated[vi]]
    train_lines = [ln for i, ln in enumerate(annotated) if i != vi]
    print(f"Hold-out line: {val_lines[0].name}  ({pick_note})")
    print(f"Training on  : {[ln.name for ln in train_lines]}")
else:
    if CFG.split_mode == "line":
        print("Only one annotated line -- falling back to a trace-block split. "
              "A held-out block of the same line shares its wavelet, gain and "
              "noise, so it flatters the model. Annotate a second line as soon "
              "as you can.")
    train_lines, val_lines = [], []
    for ln in annotated:
        W = ln.shape[1]
        v0 = L.choose_balanced_val_split(ln, CFG.val_trace_fraction, CFG.buffer_traces, CFG.patch)
        t1 = v0 - CFG.buffer_traces
        if t1 < CFG.patch:
            raise ValueError(f"{ln.name} too narrow to split. Lower val_trace_fraction.")

        naive_v0 = W - int(round(W * CFG.val_trace_fraction))
        if v0 != naive_v0:
            print(f"  {ln.name}: moved the val boundary from trace {naive_v0} to {v0} "
                  f"to keep rare classes represented on both sides of the split.")

        y_full = ln.labels()
        val_counts = {name: int((y_full[:, v0:] == k).sum()) for k, name in enumerate(L.CLASS_NAMES)}
        train_counts = {name: int((y_full[:, :t1] == k).sum()) for k, name in enumerate(L.CLASS_NAMES)}
        print(f"  {ln.name}: painted pixels -- train {train_counts} | val {val_counts}")
        zero_val = [n for n, c in val_counts.items() if c == 0]
        zero_train = [n for n, c in train_counts.items() if c == 0]
        if zero_val or zero_train:
            print(f"  WARNING: with only one annotated line, {zero_val or zero_train} has "
                  f"zero examples on {'the val side' if zero_val else 'the train side'} no "
                  f"matter where the boundary is placed -- that class's hold-out metrics "
                  f"(and the amplitude baseline, in Cell 4) will be unavailable or "
                  f"meaningless until you paint more of it or annotate a second line.")

        tr_ln = L.SeismicLine(ln.name + "_train", ln.path, ln.seismic[:, :t1],
                              ln.row_offset, ln.n_samples_full, ln.annot[:, :t1],
                              center=ln.center, scale=ln.scale,
                              sample_interval=ln.sample_interval,
                              trace_spacing=ln.trace_spacing, clip_limit=ln.clip_limit,
                              context=ln.context[:, :, :t1] if ln.context is not None else None,
                              trace_xy=ln.trace_xy[:t1] if ln.trace_xy is not None else None,
                              z_start=ln.z_start)
        va_ln = L.SeismicLine(ln.name + "_val", ln.path, ln.seismic[:, v0:],
                              ln.row_offset, ln.n_samples_full, ln.annot[:, v0:],
                              center=ln.center, scale=ln.scale,
                              sample_interval=ln.sample_interval,
                              trace_spacing=ln.trace_spacing, clip_limit=ln.clip_limit,
                              context=ln.context[:, :, v0:] if ln.context is not None else None,
                              trace_xy=ln.trace_xy[v0:] if ln.trace_xy is not None else None,
                              z_start=ln.z_start)
        train_lines.append(tr_ln)
        val_lines.append(va_ln)
    print(f"Trace split: train [0:{t1}], buffer [{t1}:{v0}], val [{v0}:{W}]")


if CFG.use_25d:
    expected_context_channels = IN_CHANNELS
    for ln in train_lines + val_lines:
        if ln.context is None:
            raise RuntimeError(
                f"use_25d=True but {ln.name} has no context stack. If this line "
                f"came from a trace-block split, the split may not have carried "
                f"context through -- check the SeismicLine construction in Cell 3.")
        if ln.context.shape[0] != expected_context_channels:
            raise RuntimeError(
                f"use_25d=True: {ln.name}'s context has {ln.context.shape[0]} channels, "
                f"expected {expected_context_channels} (2*context_radius+1). Did "
                f"context_radius change between building this line and now?")

kw = dict(patch=CFG.patch, min_label_frac=CFG.min_label_frac)
# Training data with every option (patch sizes, contact ignore band) in one
# place, shared with the k-fold: L.make_train_loader.
train_loader, train_ds = L.make_train_loader(train_lines, CFG, DEVICE)
# exclusive=True: every painted validation pixel is scored exactly once
# (overlapping patches no longer count some pixels several times).
val_ds = (L.SegmentationPatchDataset(val_lines, stride=CFG.patch,
                                     pos_oversample=1, augment=False, exclusive=True, **kw)
          if val_lines else None)
if len(train_ds) == 0 or (val_ds is not None and len(val_ds) == 0):
    raise RuntimeError(f"Empty split (train={len(train_ds)}, val={len(val_ds)}). "
                       f"Lower min_label_frac or stride_train, or paint more of the line.")

counts = train_ds.class_pixel_counts()
_sizes = L.train_patch_sizes(CFG)
print(f"\nTrain: {len(train_ds)} patches of {_sizes[0]} px (after oversampling)"
      + (f"; patch sizes {_sizes}, {len(train_loader)} batches per epoch" if len(_sizes) > 1 else ""))
print("  class pixel counts" + (" (after the contact ignore band)" if L.contact_band_spec(CFG) else "")
      + ":", dict(zip(L.CLASS_NAMES, counts.tolist())))
print(f"  rotation +/-{CFG.augment_rotation_deg} deg" if CFG.augment_rotation_deg else "  no rotation")
print(f"Val  : {len(val_ds)} patches" if val_ds is not None else
      "Val  : none (scores are out-of-fold, see Cell 3b)")

val_loader = (DataLoader(val_ds, batch_size=L.batch_size_for(CFG, CFG.patch), shuffle=False,
                         drop_last=False, num_workers=CFG.num_workers,
                         pin_memory=(DEVICE.type == "cuda"),
                         persistent_workers=(CFG.num_workers > 0))
              if val_ds is not None else None)

class_weights, _ = L.compute_class_weights(train_lines)
print(f"Class weights ({', '.join(L.CLASS_NAMES)}):")
for name, w in zip(L.CLASS_NAMES, class_weights):
    print(f"  {name:<14s} {w:.3f}")
_thin = [L.CLASS_NAMES[c] for c in L.MINORITY_CLASSES if counts[c] < 20000]
if _thin:
    print(f"NOTE: {_thin} have few training pixels. Expect an unstable validation "
          f"curve; annotate more before trusting the numbers.")


#%% [Cell 4] Amplitude baselines -- the numbers each target class has to beat
def _safe_baseline(val_lines, target_class):
    try:
        return L.class_amplitude_baseline(val_lines, target_class)
    except ValueError as e:
        print(f"  {L.CLASS_NAMES[target_class]} baseline unavailable: {e}")
        return None, None

_baseline_lines = val_lines or annotated
print("Tuned |amplitude| threshold vs. every other painted class, on "
      + ("the hold-out:" if val_lines else "all annotated lines:"))
_baseline_f1s = []
for _c in L.MINORITY_CLASSES:
    _b, _ = _safe_baseline(_baseline_lines, _c)
    if _b:
        _star = "  <-- TARGET CLASS" if _c == L.TARGET_CLASS else ""
        print(f"  {L.CLASS_NAMES[_c]:<20s} precision {_b['precision']:.4f}  "
              f"recall {_b['recall']:.4f}  F1 {_b['f1']:.4f}{_star}")
        _baseline_f1s.append(_b["f1"])
print("\nIf the CNN below does not clearly beat these, it has not learned anything\n"
      "beyond 'bright event' -- which you could pick with a colour bar.")

mean_baseline_f1 = float(np.mean(_baseline_f1s)) if _baseline_f1s else None


#%% [Cell 5] Train each architecture in CFG.archs, back to back
#
#   Same hyperparameters, same data, same loss for every architecture -- this
#   is a fair comparison of architecture only, not a tuned comparison.
#
#   final_training="all_lines": every annotated line, a fixed
#   CFG.final_epochs, weights averaged over the last CFG.swa_epochs epochs.
#   final_training="holdout": all lines but the hold-out, early stopping on it.

RUNS = {}
for arch in CFG.archs:
    print(f"\n{'=' * 70}\n  TRAINING {arch}\n{'=' * 70}")
    model = L.build_model(arch, CFG.encoder, L.N_CLASSES, DEVICE, in_channels=IN_CHANNELS,
                          decoder_dropout=CFG.decoder_dropout)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{arch} / {CFG.encoder} | {IN_CHANNELS} input channel(s) | "
          f"{L.N_CLASSES} classes | {n_par:.1f} M params")

    criterion = L.ComboLoss(class_weights, dice_weight=CFG.dice_weight, device=DEVICE)
    if FINAL_ALL_LINES:
        ckpt = None   # nothing to pick between epochs; Cell 6 saves the final checkpoint
        model, hist = L.train_model_fixed(model, train_loader, criterion, CFG, DEVICE,
                                          CFG.final_epochs, CFG.swa_epochs)
    else:
        ckpt = os.path.join(CFG.checkpoint_dir, f"segmentation_{arch}_best.pt")
        model, hist = L.train_model(model, train_loader, val_loader, criterion, CFG, DEVICE, ckpt)
    RUNS[arch] = dict(model=model, hist=hist, ckpt=ckpt)

_n_panels = 1 if FINAL_ALL_LINES else 2
fig, ax = plt.subplots(1, _n_panels, figsize=(5.5 * _n_panels, 4), squeeze=False)
ax = ax[0]
for arch, r in RUNS.items():
    ax[0].plot(r["hist"][:, 0], r["hist"][:, 1], label=arch)
    if not FINAL_ALL_LINES:
        ax[1].plot(r["hist"][:, 0], r["hist"][:, 2], label=f"{arch} minority F1")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss"); ax[0].legend(); ax[0].grid(alpha=.3)
if not FINAL_ALL_LINES:
    if mean_baseline_f1 is not None:
        ax[1].axhline(mean_baseline_f1, color="k", ls="--", lw=1, label="amplitude baseline (mean)")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val minority F1"); ax[1].legend(); ax[1].grid(alpha=.3)
show_fig(fig, "training_curves_comparison.png")


#%% [Cell 6] Class bias, final checkpoints, comparison, QC
#
#   "all_lines": bias and every score below are OUT-OF-FOLD (Cell 3b) -- each
#   line predicted by the k-fold model that never saw it, all lines pooled.
#   They describe how this training recipe does on an unseen line; the final
#   model itself has seen every line, so it can't be scored on them.
#   "holdout": bias tuned and scores measured on the hold-out line.

if FINAL_ALL_LINES:
    for arch, r in RUNS.items():
        r["bias"], r["metrics"] = OOF[arch]["bias"], OOF[arch]["metrics"]
    _eval_name = "OUT-OF-FOLD, all lines"
else:
    for arch, r in RUNS.items():
        r["bias"], r["metrics"] = L.tune_class_bias(r["model"], val_loader, DEVICE, L.N_CLASSES)
    _eval_name = f"HOLD-OUT {val_lines[0].name}"

for arch, r in RUNS.items():
    # Self-contained checkpoint: weights + bias + the preprocessing settings
    # this model was trained/validated with. This is the artifact
    # predict_saved_model.py loads; it reads its settings back out of the file.
    final_path = os.path.join(CFG.checkpoint_dir, f"segmentation_{arch}_final.pt")
    m = r["metrics"]
    _metrics = {"minority_f1": m["minority_f1"], "accuracy": m["accuracy"], "miou": m["miou"]}
    # Everything that defines how this model was trained, so a results table
    # for a paper can be rebuilt from the checkpoints alone.
    _metrics["train_settings"] = dict(
        final_training=CFG.final_training, kfold_training=CFG.kfold_training,
        epochs=CFG.final_epochs if FINAL_ALL_LINES else CFG.epochs,
        swa_epochs=CFG.swa_epochs if FINAL_ALL_LINES else 0,
        patch=CFG.patch, train_patch_sizes=L.train_patch_sizes(CFG),
        augment_rotation_deg=CFG.augment_rotation_deg,
        augment_gain_range=list(CFG.augment_gain_range), augment_gain_log=CFG.augment_gain_log,
        normalization=CFG.normalization,
        boundary_ignore_px=CFG.boundary_ignore_px,
        boundary_ignore_pairs=[list(p) for p in CFG.boundary_ignore_pairs],
        lines=[ln.name for ln in annotated])
    if FINAL_ALL_LINES:
        o = OOF[arch]
        _metrics.update(
            evaluation="out-of-fold, all annotated lines pooled"
                       + (", bias nested per line" if o["nested_bias"] else ""),
            tolerance_px=CFG.tolerance_px,
            tolerance_f1={L.CLASS_NAMES[c]: float(v[2]) for c, v in o["tol"].items()},
            per_class_f1={L.CLASS_NAMES[c]: float(m["f1"][c]) for c in range(L.N_CLASSES)},
            per_line=[{"line": pl["line"], "minority_f1": pl["minority_f1"],
                       "strict": {L.CLASS_NAMES[c]: v for c, v in pl["strict"].items()},
                       "tolerant": {L.CLASS_NAMES[c]: v for c, v in pl["tol"].items()}}
                      for pl in o["per_line"]],
            # The k-fold score with the bias nested (each line scored with a
            # bias tuned on the other lines): predict_saved_model.py ranks
            # checkpoints by kfold_mean_minority_f1.
            kfold_mean_minority_f1=o["mean_fold_minority_f1"],
            kfold_std_minority_f1=o["std_fold_minority_f1"],
            kfold_n_folds=len(o["per_line"]),
            # The bias each held-out line was scored with (tuned on the OTHER
            # lines' out-of-fold logits), so later evaluations of the fold
            # models use it rather than
            # class_bias, which was tuned on every line including that one.
            nested_bias_per_line={pl["line"]: [float(v) for v in fb]
                                  for pl, fb in zip(o["per_line"], o["fold_bias"])})
    else:
        _metrics.update(evaluation=f"hold-out line {val_lines[0].name}")
        # The k-fold score (mean over every held-out line) is the more
        # reliable one; predict_saved_model.py ranks checkpoints by it.
        if KFOLD_RESULTS and arch in KFOLD_RESULTS and KFOLD_RESULTS[arch]["folds"]:
            _metrics["kfold_mean_minority_f1"] = KFOLD_RESULTS[arch]["mean_minority_f1"]
            _metrics["kfold_std_minority_f1"] = KFOLD_RESULTS[arch]["std_minority_f1"]
            _metrics["kfold_n_folds"] = len(KFOLD_RESULTS[arch]["folds"])
    r["saved_metrics"] = _metrics
    L.save_checkpoint(final_path, r["model"], arch, IN_CHANNELS, L.N_CLASSES, r["bias"], CFG,
                      metrics=_metrics, class_names=L.CLASS_NAMES)
    print(f"Saved final checkpoint: {final_path}")
    print("  class bias: " + ", ".join(f"{L.CLASS_NAMES[c]} {r['bias'][c]:+.2f}"
                                       for c in L.MINORITY_CLASSES))

print(f"\n=== {_eval_name} COMPARISON (precision / recall / F1) ===")
header = f"{'class':<20}" + "".join(f"{a:>22}" for a in RUNS)
print(header)
for k, name in enumerate(L.CLASS_NAMES):
    row = f"{name:<20}"
    for arch, r in RUNS.items():
        m = r["metrics"]
        row += f"   {m['precision'][k]:.3f}/{m['recall'][k]:.3f}/{m['f1'][k]:.3f}"
    print(row)
print("-" * len(header))
for arch, r in RUNS.items():
    m = r["metrics"]
    print(f"{arch:<20} accuracy {m['accuracy']:.4f}  mIoU {m['miou']:.4f}  "
          f"minority F1 {m['minority_f1']:.4f}")
if mean_baseline_f1 is not None:
    print(f"{'amplitude baseline':<20} minority F1 (mean over {[L.CLASS_NAMES[c] for c in L.MINORITY_CLASSES]}) {mean_baseline_f1:.4f}")
else:
    print(f"{'amplitude baseline':<20} unavailable -- see Cell 4 for why")

if FINAL_ALL_LINES:
    _tol = CFG.tolerance_px
    print(f"\n=== MINORITY CLASSES: strict F1 vs. F1 with a {_tol}-pixel tolerance (out-of-fold) ===")
    print(f"A predicted pixel counts as right if a painted pixel of the class is within {_tol} px,")
    print("and a painted pixel counts as found if a predicted one is within it. The gap between")
    print("the two is error that is only about where exactly a boundary was drawn.")
    for c in L.MINORITY_CLASSES:
        print(f"  {L.CLASS_NAMES[c]}")
        for arch, r in RUNS.items():
            p_t, r_t, f_t = OOF[arch]["tol"][c]
            m = r["metrics"]
            print(f"    {arch:<16} strict P/R/F1 {m['precision'][c]:.3f}/{m['recall'][c]:.3f}/"
                  f"{m['f1'][c]:.3f}    tolerant P/R/F1 {p_t:.3f}/{r_t:.3f}/{f_t:.3f}")

    print(f"\n=== K-FOLD SCORE, bias nested (each line scored with a bias tuned on the "
          f"other lines only) ===")
    for arch in RUNS:
        o = OOF[arch]
        print(f"  {arch:<16} minority F1 {o['mean_fold_minority_f1']:.4f} +/- "
              f"{o['std_fold_minority_f1']:.4f}   per line "
              f"{[round(v, 3) for v in o['fold_minority_f1']]}")

    print(f"\n=== PER LINE (out-of-fold), F1 strict / tolerant ===")
    _hdr = f"{'line':<40}" + "".join(f"{a + ' ' + L.CLASS_NAMES[c][:9]:>28}"
                                     for a in RUNS for c in L.MINORITY_CLASSES)
    print(_hdr)
    for i, ln in enumerate(annotated):
        row = f"{ln.name:<40}"
        for arch in RUNS:
            pl = OOF[arch]["per_line"][i]
            for c in L.MINORITY_CLASSES:
                row += (f"{pl['strict'][c]:>21.3f} / {pl['tol'][c]:.3f}" if c in pl["strict"]
                        else f"{'not painted':>28}")
        print(row)

    _fc = OOF[next(iter(RUNS))]["focus_class"]
    _fname = L.CLASS_NAMES[_fc]
    print(f"\n=== WHERE THE {_fname.upper()} ERRORS ARE (out-of-fold, all lines) ===")
    print(f"'At a contact' = within {_tol} px of a painted {_fname}-to-<class> boundary.")
    for arch in RUNS:
        ce = OOF[arch]["contact"]
        print(f"  {arch}")
        print(f"    missed {_fname} pixels : {ce['fn']:>9,}   at a contact with any class: "
              f"{ce['fn_any_contact'] / max(ce['fn'], 1):6.1%}")
        for k in range(L.N_CLASSES):
            if k != _fc and ce["fn_as"][k]:
                print(f"        predicted as {L.CLASS_NAMES[k]:<20} {ce['fn_as'][k] / max(ce['fn'], 1):6.1%}"
                      f"   (at a {_fname}-{L.CLASS_NAMES[k]} contact: "
                      f"{ce['fn_contact'][k] / max(ce['fn'], 1):6.1%} of all missed)")
        if ce["fn_as"][L.N_CLASSES]:
            print(f"        outside the evaluated area    {ce['fn_as'][L.N_CLASSES] / max(ce['fn'], 1):6.1%}")
        print(f"    false {_fname} pixels  : {ce['fp']:>9,}   at a contact with any class: "
              f"{ce['fp_any_contact'] / max(ce['fp'], 1):6.1%}")
        for k in range(L.N_CLASSES):
            if k != _fc and ce["fp_true"][k]:
                print(f"        painted as   {L.CLASS_NAMES[k]:<20} {ce['fp_true'][k] / max(ce['fp'], 1):6.1%}"
                      f"   (at a {_fname}-{L.CLASS_NAMES[k]} contact: "
                      f"{ce['fp_contact'][k] / max(ce['fp'], 1):6.1%} of all false)")

if all("kfold_mean_minority_f1" in r["saved_metrics"] for r in RUNS.values()):
    # Same rule predict_saved_model.py uses to pick the model it applies.
    WINNER = max(RUNS, key=lambda a: RUNS[a]["saved_metrics"]["kfold_mean_minority_f1"])
    print(f"\nWinner by k-fold mean minority F1: {WINNER} -- "
          + ", ".join(f"{a}={r['saved_metrics']['kfold_mean_minority_f1']:.4f}"
                      f"+/-{r['saved_metrics']['kfold_std_minority_f1']:.4f}"
                      for a, r in RUNS.items())
          + ". This is the model predict_saved_model.py will use.")
else:
    WINNER = max(RUNS, key=lambda a: RUNS[a]["metrics"][CFG.selection_metric])
    print(f"\nWinner by {CFG.selection_metric}: {WINNER} "
          f"({RUNS[WINNER]['metrics'][CFG.selection_metric]:.4f}) -- single hold-out line; "
          f"run with run_kfold=True for a more reliable ranking.")
if len(RUNS) > 1:
    scores = sorted((r["metrics"][CFG.selection_metric] for r in RUNS.values()), reverse=True)
    if len(scores) > 1 and (scores[0] - scores[1]) < 0.03:
        print(f"NOTE: the top two architectures are close (<0.03 apart, {_eval_name}). That "
              f"can be noise rather than a real difference -- don't over-read the ranking.")

# The TARGET class's P/R/F1 is already in the per-class table above. What
# that table does NOT show is whether the model finds the right NUMBER of
# distinct bodies, which is often what the interpretation actually cares
# about. Pixel F1 can look fine while merging two objects into one or
# inventing an extra: same pixels, wrong object count.
_T = L.TARGET_CLASS
_mop = L.default_min_object_pixels(CFG)
print(f"\n=== {L.CLASS_NAMES[_T]} -- OBJECT COUNTS ({_eval_name}) ===")
if FINAL_ALL_LINES:
    n_true_obj = sum(L.ndi.label(ln.labels() == _T)[1] for ln in annotated)
    for arch, r in RUNS.items():
        n_pred_obj = sum(L.ndi.label(OOF[arch]["preds"][ln.name] == _T)[1] for ln in annotated)
        print(f"{arch:<16} painted={n_true_obj:>4d} objects   predicted={n_pred_obj:>4d} objects"
              f"   (pixel F1 {r['metrics']['f1'][_T]:.3f})")
else:
    vl = val_lines[0]
    n_true_obj = L.ndi.label(vl.labels() == _T)[1]
    for arch, r in RUNS.items():
        prob_arch, pred_map_arch, _ = L.predict_line(r["model"], vl, CFG.patch, CFG.stride_infer, DEVICE,
                                             L.N_CLASSES, class_bias=r["bias"], mc_samples=CFG.mc_samples,
                                             infer_batch_size=CFG.infer_batch_size)
        pred_clean_arch = (L.clean_prediction(pred_map_arch, prob_arch, _mop, classes=list(_mop.keys()))
                           if CFG.despeckle else pred_map_arch)
        n_pred_obj = L.ndi.label(pred_clean_arch == _T)[1]
        print(f"{arch:<16} painted={n_true_obj:>4d} objects   predicted={n_pred_obj:>4d} objects"
              f"   (pixel F1 {r['metrics']['f1'][_T]:.3f})")
print("Counts are connected components, so tightly-clustered bodies that touch count")
print("as one -- read this as a trend across runs, not an exact census. A large gap")
print("between painted and predicted counts alongside a decent pixel F1 usually means")
print("fragmentation (one body split into several) rather than missed features.")

# Confusion matrices, one panel per architecture, all recall-normalized (each
# row sums to 1: of the pixels truly in class X, the fraction predicted as
# each class) and on the same colour scale so they're directly comparable.
# The colour bar gets its own narrow column, so tight_layout can't push it on
# top of the last panel.
cm_by_arch = {}
for arch, r in RUNS.items():
    if FINAL_ALL_LINES:
        cm_by_arch[arch] = OOF[arch]["cm"]
    else:
        logits_v, true_v = L._collect_logits(r["model"], val_loader, DEVICE, L.N_CLASSES)
        pred_v = (logits_v + r["bias"]).argmax(1)
        cm_by_arch[arch] = L.confusion_matrix(pred_v, true_v, L.N_CLASSES)

n_arch = len(cm_by_arch)
fig, axes = plt.subplots(1, n_arch + 1, figsize=(6 * n_arch + 0.8, 5), squeeze=False,
                         gridspec_kw=dict(width_ratios=[1] * n_arch + [0.05]))
axes = axes[0]
for ax, (arch, cm) in zip(axes, cm_by_arch.items()):
    disp = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(disp, cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(L.N_CLASSES), L.CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(L.N_CLASSES), L.CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_title(f"{arch}  (recall, {_eval_name})")
    for i in range(L.N_CLASSES):
        for j in range(L.N_CLASSES):
            ax.text(j, i, f"{disp[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="w" if disp[i, j] < 0.6 else "k")
axes[0].set_ylabel("True")
fig.colorbar(im, cax=axes[-1])
show_fig(fig, "confusion_matrix_comparison.png")

# The same numbers as text, for the minority classes: recall says how much of
# each class was found, precision how much of what was predicted is right.
print(f"\nMinority classes ({_eval_name}), precision / recall:")
for arch, cm in cm_by_arch.items():
    m = L.metrics_from_cm(cm)
    parts = "   ".join(f"{L.CLASS_NAMES[k]} {m['precision'][k]:.3f} / {m['recall'][k]:.3f}"
                       for k in L.MINORITY_CLASSES)
    print(f"  {arch:<16} {parts}")

# Visual QC, winner only.
truth_cmap = plt.matplotlib.colors.ListedColormap(["#2ca02c", "#d62728", "#1f77b4"])
if FINAL_ALL_LINES:
    # One figure per annotated line, from the out-of-fold prediction (the fold
    # model that never saw the line), with where the target class is right,
    # missed and wrongly predicted -- to see whether the errors sit on the
    # contacts or are whole bodies missed / invented.
    for ln in annotated:
        pred_oof = OOF[WINNER]["preds"][ln.name]
        truth = ln.labels()
        err = np.full(truth.shape, np.nan)
        err[(truth == _T) & (pred_oof == _T)] = 0                                   # found
        err[(truth == _T) & (pred_oof != _T)] = 1                                   # missed
        err[(pred_oof == _T) & (truth != _T) & (truth != L.IGNORE_INDEX)] = 2       # false
        fig, axes = plt.subplots(4, 1, figsize=(15, 13), sharex=True)
        axes[0].imshow(ln.seismic, aspect=aspect_for(ln), **L.seismic_imshow_kw())
        axes[0].set_title(f"(a) {ln.name} -- seismic")
        L.imshow_classes(axes[1], truth, roi_mask=ln.roi_mask, aspect=aspect_for(ln))
        axes[1].set_title("(b) painted labels (blank = unpainted, not defaulted)")
        L.imshow_classes(axes[2], pred_oof, roi_mask=ln.roi_mask, aspect=aspect_for(ln))
        axes[2].set_title(f"(c) predicted by the {WINNER} fold model that never saw this line "
                          f"(out-of-fold, 1 pass{', despeckled' if CFG.despeckle else ''})")
        axes[3].imshow(ln.seismic, aspect=aspect_for(ln), **L.seismic_imshow_kw())
        axes[3].imshow(err, cmap=truth_cmap, vmin=-0.5, vmax=2.5, aspect=aspect_for(ln),
                       interpolation="nearest")
        axes[3].set_title(f"(d) {L.CLASS_NAMES[_T]}: green = found, red = missed, "
                          f"blue = predicted where another class is painted")
        for a in axes:
            a.set_ylabel("Sample")
        axes[3].set_xlabel("Trace")
        show_fig(fig, f"qc_oof_{ln.name}_{WINNER}.png")
else:
    # Hold-out line, final model.
    model, bias = RUNS[WINNER]["model"], RUNS[WINNER]["bias"]
    vl = val_lines[0]
    prob_map, pred_map, unc_map = L.predict_line(model, vl, CFG.patch, CFG.stride_infer, DEVICE,
                                          L.N_CLASSES, class_bias=bias, mc_samples=CFG.mc_samples,
                                          infer_batch_size=CFG.infer_batch_size)
    pred_clean = (L.clean_prediction(pred_map, prob_map, _mop, classes=list(_mop.keys()))
                  if CFG.despeckle else pred_map)
    truth = vl.labels()

    fig, axes = plt.subplots(4, 1, figsize=(15, 13), sharex=True)
    axes[0].imshow(vl.seismic, aspect=aspect_for(vl), **L.seismic_imshow_kw())
    axes[0].set_title(f"(a) {vl.name} -- seismic  [held-out line]")
    L.imshow_classes(axes[1], truth, roi_mask=vl.roi_mask, aspect=aspect_for(vl))
    axes[1].set_title("(b) painted labels (blank = unpainted, not defaulted)")
    L.imshow_classes(axes[2], pred_clean, roi_mask=vl.roi_mask, aspect=aspect_for(vl))
    axes[2].set_title(f"(c) predicted classes -- {WINNER}")
    im = axes[3].imshow(np.where(vl.roi_mask, unc_map, np.nan), cmap="inferno", aspect=aspect_for(vl))
    axes[3].set_title("(d) epistemic uncertainty (MC dropout)")
    cbar = fig.colorbar(im, ax=axes[3], orientation="horizontal", fraction=.05, pad=.15)
    cbar.set_label("epistemic uncertainty (std of winning-class probability)")
    for a in axes:
        a.set_ylabel("Sample")
    axes[3].set_xlabel("Trace")
    show_fig(fig, f"qc_{vl.name}_{WINNER}.png")


print(f"\nDone. Checkpoints in {CFG.checkpoint_dir}")
print("To apply them to new seismic (2D lines, every Nth line of a 3D volume, or a full")
print("probability cube), run predict_saved_model.py -- it loads these checkpoints and")
print("reads every training/preprocessing setting back out of them.")
