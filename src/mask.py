import json
import numpy as np
import cv2
import os


# -----------------------------
# PATHS
# -----------------------------

json_path = r"MAGFiLO_1.0_Annotations_kaggle2026_train.json"

# Folder containing your train images
train_folder = r"MAGFiLO_1.0_Kaggle_2026\train"

# Folder where we will save masks
mask_folder = r"masks"


# -----------------------------
# LOAD JSON
# -----------------------------

with open(json_path, "r") as f:
    data = json.load(f)


# -----------------------------
# TAKE FIRST IMAGE
# -----------------------------

image_info = data["images"][0]

image_name = image_info["file_name"]
image_id = image_info["id"]

height = image_info["height"]
width = image_info["width"]


print("Image:", image_name)
print("Image ID:", image_id)
print("Size:", width, "x", height)


# -----------------------------
# CREATE EMPTY MASK
# -----------------------------

mask = np.zeros((height, width), dtype=np.uint8)


# -----------------------------
# FIND ALL ANNOTATIONS
# -----------------------------

annotations = []

for annotation in data["annotations"]:

    if annotation["image_id"] == image_id:
        annotations.append(annotation)


print("Number of filaments:", len(annotations))


# -----------------------------
# DRAW ALL FILAMENT POLYGONS
# -----------------------------

for annotation in annotations:

    segmentation = annotation["segmentation"]

    for polygon in segmentation:

        points = np.array(polygon, dtype=np.float32)

        # Convert:
        # [x1,y1,x2,y2,x3,y3,...]
        #
        # into:
        # [[x1,y1],
        #  [x2,y2],
        #  [x3,y3]]

        points = points.reshape(-1, 2)

        # OpenCV needs integer pixel coordinates
        points = points.astype(np.int32)

        # Draw filled polygon
        cv2.fillPoly(mask, [points], 255)


# -----------------------------
# CREATE MASK FOLDER
# -----------------------------

os.makedirs(mask_folder, exist_ok=True)


# -----------------------------
# SAVE MASK
# -----------------------------

mask_name = os.path.splitext(image_name)[0] + ".png"

mask_path = os.path.join(mask_folder, mask_name)

cv2.imwrite(mask_path, mask)

print("\nMask saved successfully!")
print(mask_path)