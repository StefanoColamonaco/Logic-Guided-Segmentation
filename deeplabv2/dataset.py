import os
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from utils.utils import read_split

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DeepLabDataset(Dataset):
    """Pascal VOC images paired with ground-truth masks or pseudo-labels from `mask_root`.

    With `augment`, samples are randomly rescaled (0.5-1.5x), cropped to `crop_size` and flipped.
    Otherwise images are returned at full resolution.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        mask_root: str = None,
        augment: bool = False,
        crop_size: int = 321,
        ignore_index: int = 255,
    ):
        self.augment = augment
        self.crop_size = crop_size
        self.ignore_index = ignore_index

        mask_dir = mask_root or os.path.join(root, "segmentations")
        names = read_split(os.path.join(root, f"{split}.txt"))
        self.images = [os.path.join(root, "images", f"{name}.jpg") for name in names]
        self.masks = [os.path.join(mask_dir, f"{name}.png") for name in names]
        print(f"Found {len(self.images)} images in split {split}")

    def __len__(self):
        return len(self.images)

    def __augment(self, image: Image.Image, mask: Image.Image):
        scale = random.uniform(0.5, 1.5)
        w, h = image.size
        new_w, new_h = int(w * scale), int(h * scale)
        image = TF.resize(image, (new_h, new_w), interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, (new_h, new_w), interpolation=TF.InterpolationMode.NEAREST)

        w, h = image.size
        pad_w = max(self.crop_size - w, 0)
        pad_h = max(self.crop_size - h, 0)
        if pad_w > 0 or pad_h > 0:
            image = TF.pad(image, (0, 0, pad_w, pad_h), fill=0)
            mask = TF.pad(mask, (0, 0, pad_w, pad_h), fill=self.ignore_index)
            w, h = image.size

        i = random.randint(0, h - self.crop_size)
        j = random.randint(0, w - self.crop_size)
        image = TF.crop(image, i, j, self.crop_size, self.crop_size)
        mask = TF.crop(mask, i, j, self.crop_size, self.crop_size)

        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        return image, mask

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        mask = Image.open(self.masks[idx])

        if self.augment:
            image, mask = self.__augment(image, mask)

        image = TF.normalize(TF.to_tensor(image), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask = torch.from_numpy(np.array(mask)).long()

        return image, mask
