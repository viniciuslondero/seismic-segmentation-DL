# Environment

The environment all results were produced with (recorded 2026-11-27):
conda environment `seismic_dl`, Python 3.11.15, Windows 11,
NVIDIA RTX 4000 Ada (20 GB), CUDA 12.1, cuDNN 9.1.

| Package | Version |
|---|---|
| torch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| segmentation-models-pytorch | 0.5.0 |
| timm | 1.0.28 |
| numpy | 2.4.4 |
| scipy | 1.17.1 |
| matplotlib | 3.11.1 |
| segyio | 1.9.14 |
| napari | 0.8.0 |

## Recreate it

```
# 1. Create and activate the environment
conda create -n seismic_dl python=3.11 -y
conda activate seismic_dl

# 2. PyTorch with CUDA 12.1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Everything else, at the versions above
pip install segmentation-models-pytorch==0.5.0 timm==1.0.28 numpy==2.4.4 scipy==1.17.1 matplotlib==3.11.1 segyio==1.9.14 napari==0.8.0

# 4. Check the imports and that the GPU is used
python -c "import numpy, scipy, matplotlib, segyio, torch, segmentation_models_pytorch, napari; print('All imports OK')"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

napari is only needed for painting (`annotate_mode` other than "skip").
