import os
import cv2
import nibabel as nib
import numpy as np
from tqdm import tqdm


curr_dir = os.getcwd()
input_gt_dir = r"dataset/label_192/ground truths"
input_img_dir = r"dataset/label_192/images"

input_gt_path = os.path.join(curr_dir,input_gt_dir)
input_img_path = os.path.join(curr_dir,input_img_dir)

class_colours = np.array([
    [0, 0, 0],        # 0 background
    [255, 0, 0],      # 1 epidural
    [0, 255, 0],      # 2 intraparenchymal
    [0, 0, 255],      # 3 intraventricular
    [255, 255, 0],    # 4 subarachnoid
    [255, 0, 255],    # 5 subdural
], dtype=np.uint8)

def normalize(image):
    clip_img = np.clip(image,-20,100)
    norm = ((clip_img + 20)/120) * 255

    return norm.astype(np.uint8)

for folder in tqdm(sorted(os.listdir(input_img_path)), desc="Processing images"):
    folder_path = os.path.join(input_img_path,folder)
    for file in os.listdir(folder_path):
        if file.endswith(".nii"):
            file_path = os.path.join(folder_path,file)

            img = nib.load(file_path).get_fdata()
            norm_img = normalize(img)

            num_slices = norm_img.shape[2]
            idx_slice = 0

            file_name = file.replace(".nii","")
            while idx_slice < num_slices:
                slice_img = norm_img[:,:,idx_slice]
                slice_img = cv2.cvtColor(slice_img, cv2.COLOR_GRAY2BGR)

                new_name = f"{file_name}_slice{idx_slice}.png"
                cv2.imwrite(os.path.join(folder_path,new_name),slice_img)
                idx_slice += 1


for folder in tqdm(sorted(os.listdir(input_gt_path)), desc="Processing masks"):
    folder_path = os.path.join(input_gt_path,folder)
    for file in os.listdir(folder_path):
        if file.endswith(".nii"):
            file_path = os.path.join(folder_path,file)

            mask = nib.load(file_path).get_fdata()
            colour_mask = mask.astype(np.uint8)
            num_slices = colour_mask.shape[2]
            idx_slice = 0

            file_name = file.replace(".nii","")
            while idx_slice < num_slices:
                slice_mask = colour_mask[:,:,idx_slice]

                new_name = f"{file_name}_slice{idx_slice}.png"
                cv2.imwrite(os.path.join(folder_path,new_name),slice_mask)
                idx_slice += 1