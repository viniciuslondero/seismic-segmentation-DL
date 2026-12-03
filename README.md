# seismic-segmentation-DL

Pixel-wise classification of seismic data with deep learning. You paint a few
2D lines by hand, train U-Net, U-Net++ and DeepLabV3+ models on them, and
predict every line of a 3D volume. The output is SEG-Y class and probability
cubes that load in any interpretation software.

Nothing is tied to a particular set of classes: you define the class names,
colours and which ones are rare in one block of the training script.

## What it does

- **Manual annotation in napari.** Every pixel's class comes only from what you
  painted. Unpainted pixels are ignored, never assumed to be a default class.
- **2.5D input.** Neighbouring lines from the 3D volume are stacked as extra
  input channels, which reduces flicker between adjacent predicted lines.
- **Honest scores with few lines.** Leave-one-line-out k-fold: each line is
  scored by a model that never saw it, and the per-class bias is tuned the same
  way. Strict and boundary-tolerant F1 are reported per class.
- **Rare and thin classes.** Oversampling and Dice loss for minority classes,
  random rotation, and patches of several sizes.
- **3D prediction.** Class and probability cubes along inlines, crosslines or
  both, combined pixel by pixel (mean or per-class maximum), with Monte Carlo
  dropout. Runs on volumes larger than RAM.
- **Point cloud export.** Any predicted cube can be written as an x y z value
  text file.

## Requirements

Python 3.11 with PyTorch and a CUDA GPU (developed on 20 GB of VRAM), plus
segmentation-models-pytorch, segyio, napari, numpy, scipy and matplotlib. The
exact versions and the commands to recreate the environment are in
[environment.md](environment.md).

## Data layout

Put the scripts in one folder and the data next to them:

```
<project>/
  3D_Seismic/          your 3D volume(s), SEG-Y
  TrainingSeismic/     2D lines exported as SEG-Y (optional: lines can be read
                       straight from the volume instead)
  segmentation_output/ created by the scripts: annotations, checkpoints,
                       figures, predicted cubes
```

Inline and crossline numbers are read from trace header bytes 189 and 193
(SEG-Y rev1). If your volume uses other bytes, set `iline_byte` and `xline_byte`
in the scripts.

## Workflow

1. **Define your classes.** Edit `CLASS_SCHEME` at the top of
   `train_segmentation.py`: a name, colour and index per class. Mark rare
   classes `minority=True` and the class you care most about `target=True`.
   The example uses `Class 1` to `Class 6`.
2. **Choose the training lines.** In the QUICK CONFIG section, set
   `train_inlines` and `train_xlines` and, if you have several volumes,
   `survey_volumes`.
3. **Annotate and train.** Run `python train_segmentation.py`. napari opens on
   each line in turn; paint, close the window, and the next line opens. After
   the last line the script runs the k-fold, trains the final models and saves
   one checkpoint per architecture. Annotations are saved, so later runs skip
   the lines already painted.
4. **Predict.** In `predict_saved_model.py`, set `predict_volume_path`,
   `predict_direction` (`"inline"`, `"xline"` or `"both"`) and
   `predict_line_range`, then run it. It loads the best checkpoint and reads all
   preprocessing settings and the class scheme from it.
5. **Point cloud (optional).** `segy_to_point_cloud.py` converts a cube to a
   point cloud.

The scripts are organised in `#%%` cells, so they can also be run cell by cell
in Spyder or VS Code.

## Scripts

| File | Purpose |
|---|---|
| `train_segmentation.py` | Annotation, k-fold evaluation, training, checkpoints |
| `predict_saved_model.py` | Prediction on 2D lines or a 3D volume; SEG-Y cubes |
| `seismic_seg_lib.py` | The library both use: data, models, training, metrics, SEG-Y I/O |
| `segy_to_point_cloud.py` | Exports a class or probability cube as an x y z value text file |

## Outputs

Predicted cubes are written to `segmentation_output/predictions_3d/`:

- `class_cube_<model>_<direction>_<range>_step<n>.sgy`: class index per sample,
  -1 where nothing was predicted.
- `<class>_prob_cube_....sgy`: the probability of one class, from 0 to 1.

The cubes keep the geometry and coordinates of the source volume.

## License

MIT; see [LICENSE](LICENSE).
