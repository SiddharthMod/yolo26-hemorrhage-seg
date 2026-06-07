import os
import re
import math
import time
import random
import nibabel as nib
import numpy as np
import pyvista as pv
import vtk
from scipy.ndimage import zoom
from skimage.measure import marching_cubes
from ultralytics import YOLO
from tqdm import tqdm

vtk.vtkObject.GlobalWarningDisplayOff()

CT_FOLDER = "ID_b85bdbe9_ID_cb52cd5d53.nii"  

CLASS_LABELS = {
    1: "Epidural",
    2: "Intraparenchymal",
    3: "Intraventricular",
    4: "Subarachnoid",
    5: "Subdural",
}
CLASS_COLORS_RGB = np.array([
    [0, 0, 0],
    [255, 0, 0],
    [0, 255, 0],
    [0, 0, 255],
    [255, 255, 0],
    [255, 0, 255],
], dtype=np.uint8)
COLORS = {
    1: (1.0, 0.2, 0.2),
    2: (0.2, 1.0, 0.2),
    3: (0.3, 0.6, 1.0),
    4: (1.0, 0.9, 0.1),
    5: (1.0, 0.3, 1.0),
}
BRAIN_OPACITY = 0.1
PRED_OPACITY = 1.0
ROTATION_SPEED = 0.015

curr_dir = os.getcwd()
img_root = os.path.join(curr_dir, "dataset", "label_192", "images")
gt_root = os.path.join(curr_dir, "dataset", "label_192", "ground truths")
model_path = os.path.join(curr_dir, "runs", "semantic", "train", "weights", "best.pt")

model = YOLO(model_path)
folder = CT_FOLDER if CT_FOLDER else random.choice(sorted(os.listdir(img_root)))
print(f"CT scan: {folder}")

img_dir = os.path.join(img_root, folder)
gt_dir = os.path.join(gt_root, folder)
nii_name = folder.replace(".nii", "") + ".nii"
nii_img_path = os.path.join(img_dir, nii_name)
nii_gt_path = os.path.join(gt_dir, nii_name)

# load and resample NII volumes
nib_img = nib.load(nii_img_path)
img_vol = nib_img.get_fdata()
gt_vol = nib.load(nii_gt_path).get_fdata().astype(np.uint8)
real_spacing = nib_img.header.get_zooms()[:3]
z_scale = real_spacing[2] / real_spacing[0]
scale = (1, 1, z_scale)
spacing = (float(real_spacing[0]),) * 3
img_vol = zoom(img_vol, scale, order=1)
gt_vol = zoom(gt_vol, scale, order=0)

# run model on PNG slices and stack into a 3D volume
def slice_num(f):
    m = re.search(r"slice(\d+)", f)
    return int(m.group(1)) if m else 0

slices = sorted([f for f in os.listdir(img_dir) if f.endswith(".png")], key=slice_num)
pred_slices = []
for fname in tqdm(slices, desc="Inference"):
    result = model.predict(os.path.join(img_dir, fname), verbose=False, device=0)[0]
    pred_slices.append(result.semantic_mask.data.cpu().numpy().astype(np.uint8))

pred_vol = np.stack(pred_slices, axis=-1)
if pred_vol.shape[:2] != img_vol.shape[:2]:
    sh, sw = img_vol.shape[:2]
    ph, pw = pred_vol.shape[:2]
    pred_vol = zoom(pred_vol, (sh / ph, sw / pw, 1), order=0)
pred_vol = zoom(pred_vol, scale, order=0)

# build meshes via marching cubes
brain_clip = np.clip(img_vol, -20, 100)
vb, fb, _, _ = marching_cubes(brain_clip, level=30, spacing=spacing)
brain_mesh = pv.PolyData(vb, np.column_stack([np.full(len(fb), 3), fb]).astype(int))

def build_class_mesh(vol, class_id):
    binary = (vol == class_id).astype(np.float32)
    if binary.sum() == 0:
        return None
    verts, faces, _, _ = marching_cubes(binary, level=0.5, spacing=spacing)
    return pv.PolyData(verts, np.column_stack([np.full(len(faces), 3), faces]).astype(int))

# render
plotter = pv.Plotter(window_size=(1200, 900))
plotter.background_color = "black"
plotter.add_mesh(brain_mesh, color="w", opacity=BRAIN_OPACITY)

legend_entries = []
for c, name in CLASS_LABELS.items():
    mesh = build_class_mesh(pred_vol, c)
    if mesh is None:
        continue
    plotter.add_mesh(mesh, color=COLORS[c], opacity=PRED_OPACITY)
    legend_entries.append([name, COLORS[c]])

plotter.add_text("Brain Hemorrhage - Prediction", font_size=12, color="white", position="upper_left")
if legend_entries:
    plotter.add_legend(legend_entries, bcolor=(0.1, 0.1, 0.1), face="rectangle",
                       size=(0.12, 0.03 * len(legend_entries)), loc="upper right")

# orbit camera in XY plane above the skull
bounds = brain_mesh.bounds
center = np.array(brain_mesh.center)
xy_radius = max(bounds[1]-bounds[0], bounds[3]-bounds[2]) * 3.0
z_height = bounds[5] + (bounds[5]-bounds[4]) * 0.8

plotter.show(auto_close=False, interactive_update=True)

angle = 0.0
try:
    while True:
        plotter.camera.position = (center[0] + xy_radius * math.cos(angle),
                                   center[1] + xy_radius * math.sin(angle),
                                   z_height)
        plotter.camera.focal_point = tuple(center)
        plotter.camera.up = (0, 0, 1)
        plotter.update()
        angle += ROTATION_SPEED
        time.sleep(0.03)
except BaseException:
    pass
