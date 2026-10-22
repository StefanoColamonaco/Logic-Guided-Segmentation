import glob
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoImageProcessor

from parsing.refuge import find_refuge_mask, remap_refuge_mask
from utils.utils import read_split


class Mask2FormerDataset(Dataset):
    """Pascal VOC or REFUGE2 images with ground-truth masks or pseudo-labels from `mask_root`."""

    def __init__(self, dataset_name: str, root: str, split: str, mask_root: str, processor_name: str):
        self.processor = AutoImageProcessor.from_pretrained(processor_name)
        # REFUGE2 ground truth stores grey levels; pseudo-labels already hold class indices.
        self.remap_refuge = dataset_name == "refuge" and mask_root is None

        if dataset_name == "refuge":
            subset_dir = os.path.join(root, split)
            self.images = sorted(glob.glob(os.path.join(subset_dir, "images", "*")))
            self.masks = [
                os.path.join(mask_root, f"{os.path.splitext(os.path.basename(path))[0]}.png")
                if mask_root
                else find_refuge_mask(subset_dir, os.path.basename(path))
                for path in self.images
            ]
        elif dataset_name == "pascal_voc":
            mask_dir = mask_root or os.path.join(root, "segmentations")
            names = read_split(os.path.join(root, f"{split}.txt"))
            self.images = [os.path.join(root, "images", f"{name}.jpg") for name in names]
            self.masks = [os.path.join(mask_dir, f"{name}.png") for name in names]
        else:
            raise ValueError(f"Unknown dataset name: {dataset_name}")

        print(f"Found {len(self.images)} images in split {split}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        mask = np.array(Image.open(self.masks[idx]))
        if self.remap_refuge:
            mask = remap_refuge_mask(mask)

        inputs = self.processor(images=image, segmentation_maps=mask, return_tensors="pt")
        for k, v in inputs.items():
            inputs[k] = v.squeeze(0) if torch.is_tensor(v) else v[0]

        # Kept at full resolution so that metrics are computed against the original mask.
        inputs["original_mask"] = torch.from_numpy(mask).long()

        return inputs


def collate_fn(batch: list) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "mask_labels": [item["mask_labels"] for item in batch],
        "class_labels": [item["class_labels"] for item in batch],
        "original_masks": [item["original_mask"] for item in batch],
    }
