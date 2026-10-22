import os

from PIL import Image

from parsing.annotations import PASCAL_CLASSES, SCRIBBLESUP_ALIASES
from parsing.base import WeakSegmentationDataset
from utils.utils import read_split


class PascalVOC2012(WeakSegmentationDataset):
    classes = PASCAL_CLASSES
    scribble_aliases = SCRIBBLESUP_ALIASES

    def __init__(self, root: str, split: str, embeddings_dir: str):
        super().__init__(embeddings_dir)
        assert split in ["train", "val"]

        self.samples = [
            {
                "name": name,
                "image": os.path.join(root, "images", f"{name}.jpg"),
                "segmentation": os.path.join(root, "segmentations", f"{name}.png"),
                "bbox": os.path.join(root, "annotations", f"{name}.xml"),
                "scribble": os.path.join(root, "scribbles", f"{name}.xml"),
                "oversegmentation": os.path.join(root, "oversegmentations", f"{name}.npy"),
            }
            for name in read_split(os.path.join(root, f"{split}.txt"))
        ]

    def load_segmentation(self, path: str) -> Image.Image:
        return Image.open(path)
