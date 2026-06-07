# yolo26-hemorrhage-seg

Application of YOLO26 semantic segmentation to medical imaging. Fine-tuned on brain CT scans to detect and segment 5 types of intracranial hemorrhage.

![3D Brain Rendering](assets/demo.gif)

## Overview

This project fine-tunes the YOLO26-sem model on the BHSD (Brain Hemorrhage Segmentation Dataset) to perform multi-class semantic segmentation of intracranial hemorrhages on non-contrast head CT scans. Predicted 2D slice masks are then stacked and reconstructed into a 3D volume, allowing interactive visualization of hemorrhage locations inside the skull.

## Hemorrhage Classes

| Class ID | Type | Color |
|----------|------|-------|
| 0 | Background | Black |
| 1 | Epidural (EDH) | Red |
| 2 | Intraparenchymal (IPH) | Green |
| 3 | Intraventricular (IVH) | Blue |
| 4 | Subarachnoid (SAH) | Yellow |
| 5 | Subdural (SDH) | Magenta |

## Pipeline

**Preprocessing**
- Load 3D NIfTI (.nii) volumes using nibabel
- Apply brain CT windowing (clipping to -20 to 100 HU) for optimal hemorrhage contrast

**Training**
- Fine-tune YOLO26n-sem / YOLO26s-sem on preprocessed 2D slices
- Handle class imbalance by filtering empty slices

**3D Visualization**
- Run YOLO26-sem infererence
- Stack 2D predictions into a 3D array
- Interpolate to isotropic voxel spacing using scipy
- Render 3D CT scan with colored hemorrhage predicted regions

## Tech Stack

- **YOLO26** for semantic segmentation
- **nibabel** for NIfTI loading and header parsing
- **OpenCV** for image processing and saving
- **scipy** for isotropic volume interpolation
- **scikit-image** for marching cubes mesh extraction
- **PyVista** for interactive 3D rendering

## Dataset

This project uses the **BHSD (Brain Hemorrhage Segmentation Dataset)** containing 192 labeled CT volumes with voxel-level annotations across 5 hemorrhage subtypes.

Paper: Wu et al., "BHSD: A 3D Multi-Class Brain Hemorrhage Segmentation Dataset", MLMI Workshop at MICCAI 2023

Dataset: [github.com/White65534/BHSD](https://github.com/White65534/BHSD)

## Getting Started

```bash
git clone https://github.com/SiddharthMod/yolo26-hemorrhage-seg.git
cd yolo26-hemorrhage-seg
pip install ultralytics nibabel opencv-python scipy scikit-image pyvista tqdm
```

1. Download the BHSD dataset. The final dataset directory must follow this structure:
```
dataset/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```
2. Run preprocessing to extract 2D slices from NIfTI volumes
```bash
python preprocess.py
```
3. Train the model
```bash
python train.py
```
4. Visualize 3D predictions on a CT volume
```bash
python visualize.py
```

## Acknowledgements

- [BHSD Dataset](https://github.com/White65534/BHSD) by Wu et al.
- [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics)