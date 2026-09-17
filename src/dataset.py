import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
# CUSTOM DATASET
class FilamentDataset(Dataset):

    def __init__(self, images_folder, masks_folder):

        self.images_folder = images_folder
        self.masks_folder = masks_folder
        # Get all image filenames
        self.image_files = []
        for file in os.listdir(images_folder):

            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                self.image_files.append(file)
        # Sort so order remains consistent
        self.image_files.sort()

        # IMAGE TRANSFORM
        self.image_transform = transforms.Compose([

            transforms.Resize((256, 256)),

            transforms.ToTensor()

        ])

        # MASK TRANSFORM
        self.mask_transform = transforms.Compose([

            transforms.Resize(
                (256, 256),
                interpolation=transforms.InterpolationMode.NEAREST
            ),

            transforms.ToTensor()

        ])

    # TOTAL NUMBER OF SAMPLES
    def __len__(self):

        return len(self.image_files)

    # GET ONE IMAGE + MASK

    def __getitem__(self, index):
        # IMAGE NAME
        image_name = self.image_files[index]

        # CREATE CORRESPONDING MASK NAME
        image_base = os.path.splitext(image_name)[0]
        mask_name = image_base + ".png"

        # COMPLETE PATHS


        image_path = os.path.join(
            self.images_folder,
            image_name
        )


        mask_path = os.path.join(
            self.masks_folder,
            mask_name
        )
        # LOAD IMAGE
        
        image = Image.open(image_path).convert("RGB")
        # LOAD MASK
        mask = Image.open(mask_path).convert("L")
        # APPLY TRANSFORMS
 
        image = self.image_transform(image)

        mask = self.mask_transform(mask)


        # MAKE MASK STRICTLY 0 OR 1
        mask = (mask > 0.5).float()


        return image, mask