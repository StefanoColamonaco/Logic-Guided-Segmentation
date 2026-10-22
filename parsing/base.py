import os
from abc import abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from skimage.segmentation import quickshift
from torch.utils.data import Dataset

from parsing.annotations import AnnotationXMLParser


class WeakSegmentationDataset(Dataset):
    """Images paired with weak labels, superpixels and cached SAM image embeddings.

    Subclasses fill `self.samples` with one dict of file paths per image (keys: name, image,
    segmentation, bbox, scribble, oversegmentation) and define how ground-truth masks are read.
    Superpixels and embeddings are computed on first use and cached next to the data.
    """

    classes: Dict[str, int]
    scribble_aliases: Optional[Dict[str, str]] = None

    def __init__(self, embeddings_dir: str):
        self.embeddings_dir = embeddings_dir
        self.samples: List[dict] = []

    @abstractmethod
    def load_segmentation(self, path: str) -> Image.Image:
        """Return the ground-truth mask with class indices as pixel values."""

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[Image.Image, dict]:
        sample = self.samples[idx]
        image = Image.open(sample["image"]).convert("RGB")
        image_shape = image.size[::-1]

        bboxes = AnnotationXMLParser(sample["bbox"], self.classes).get_bboxes()
        scribbles = AnnotationXMLParser(sample["scribble"], self.classes, self.scribble_aliases).get_scribbles()
        scribbles = [
            {
                "scribble": np.clip(scribble["scribble"], 0, np.array(image_shape) - 1).astype(np.int32),
                "tag": scribble["tag"],
            }
            for scribble in scribbles
        ]

        labels = {
            "image_name": sample["name"],
            "segmentation": self.load_segmentation(sample["segmentation"]),
            "bboxes": bboxes,
            "scribbles": scribbles,
            "oversegmentation": self.__load_oversegmentation(image, sample["oversegmentation"]),
            "embedding_path": os.path.join(self.embeddings_dir, f"{sample['name']}.pth"),
        }

        if os.path.exists(labels["embedding_path"]):
            labels["sam_encoder_outputs"] = torch.load(labels["embedding_path"], weights_only=True)

        return image, labels

    @staticmethod
    def __load_oversegmentation(image: Image.Image, path: str) -> np.ndarray:
        if os.path.exists(path):
            return np.load(path)

        segments = quickshift(np.asarray(image), kernel_size=3, max_dist=6, ratio=0.5)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, segments)
        return segments


def collate_fn(batch):
    images, labels = zip(*batch)
    return list(images), list(labels)
