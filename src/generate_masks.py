import json
import os

import cv2
import numpy as np


# ============================================================
# GET THE FOLDER WHERE THIS PYTHON FILE IS LOCATED
# ============================================================

project_folder = os.path.dirname(os.path.abspath(__file__))


# ============================================================
# FIND THE JSON FILE AUTOMATICALLY
# ============================================================

json_files = []

for file in os.listdir(project_folder):
    if file.endswith(".json"):
        json_files.append(file)


if len(json_files) == 0:
    print("ERROR: No JSON file found in the project folder.")
    print("Project folder:", project_folder)
    exit()


if len(json_files) > 1:
    print("Multiple JSON files found:")
    
    for file in json_files:
        print(file)

    exit()


json_path = os.path.join(project_folder, json_files[0])

print("Using JSON file:")
print(json_path)


# ============================================================
# MASK OUTPUT FOLDER
# ============================================================

masks_folder = os.path.join(project_folder, "masks")

os.makedirs(masks_folder, exist_ok=True)


# ============================================================
# LOAD JSON
# ============================================================

with open(json_path, "r") as f:
    data = json.load(f)


print("\nJSON loaded successfully!")

print("Number of images:", len(data["images"]))
print("Number of annotations:", len(data["annotations"]))


# ============================================================
# ORGANIZE ANNOTATIONS BY IMAGE ID
#
# Example:
#
# image_id
#     ↓
# list of all filaments belonging to that image
# ============================================================

annotations_by_image = {}


for annotation in data["annotations"]:

    image_id = annotation["image_id"]

    if image_id not in annotations_by_image:

        annotations_by_image[image_id] = []

    annotations_by_image[image_id].append(annotation)


# ============================================================
# GENERATE MASK FOR EVERY IMAGE
# ============================================================

created_masks = 0


for i, image_info in enumerate(data["images"]):


    # --------------------------------------------------------
    # GET IMAGE INFORMATION
    # --------------------------------------------------------

    image_name = image_info["file_name"]

    image_id = image_info["id"]

    height = image_info["height"]

    width = image_info["width"]


    # --------------------------------------------------------
    # CREATE EMPTY BLACK MASK
    #
    # Shape:
    #
    # height × width
    #
    # Initially every pixel = 0 (black)
    # --------------------------------------------------------

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # GET ALL FILAMENTS BELONGING TO THIS IMAGE
    # --------------------------------------------------------

    image_annotations = annotations_by_image.get(
        image_id,
        []
    )


    # --------------------------------------------------------
    # DRAW EVERY FILAMENT
    # --------------------------------------------------------

    for annotation in image_annotations:


        segmentation = annotation["segmentation"]


        # One annotation may contain one or more polygons
        for polygon in segmentation:


            # Convert polygon into NumPy array
            points = np.array(
                polygon,
                dtype=np.float32
            )


            # Convert:
            #
            # [x1, y1, x2, y2, x3, y3, ...]
            #
            # into:
            #
            # [[x1, y1],
            #  [x2, y2],
            #  [x3, y3],
            #  ...]
            #

            points = points.reshape(-1, 2)


            # OpenCV needs integer pixel coordinates

            points = points.astype(np.int32)


            # Draw the filament polygon
            #
            # 255 = white
            #

            cv2.fillPoly(
                mask,
                [points],
                255
            )


    # --------------------------------------------------------
    # CREATE MASK FILENAME
    #
    # Example:
    #
    # image.jpeg
    #      ↓
    # image.png
    # --------------------------------------------------------

    image_without_extension = os.path.splitext(
        image_name
    )[0]


    mask_name = image_without_extension + ".png"


    mask_path = os.path.join(
        masks_folder,
        mask_name
    )


    # --------------------------------------------------------
    # SAVE MASK
    # --------------------------------------------------------

    success = cv2.imwrite(
        mask_path,
        mask
    )


    if success:

        created_masks += 1


    # --------------------------------------------------------
    # SHOW PROGRESS
    # --------------------------------------------------------

    print(
        f"[{i + 1}/{len(data['images'])}] "
        f"Created: {mask_name} | "
        f"Filaments: {len(image_annotations)}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)

print("GROUND TRUTH MASK GENERATION COMPLETE!")

print("Total masks created:", created_masks)

print("Masks saved in:")

print(masks_folder)

print("=" * 60)