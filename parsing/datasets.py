import os

from parsing.base import WeakSegmentationDataset
from parsing.pascal_voc import PascalVOC2012
from parsing.refuge import Refuge2


def get_dataset(config: dict, split: str) -> WeakSegmentationDataset:
    dataset_config = config["DATASET"]
    name = dataset_config["NAME"]
    root = dataset_config["PATH"]
    model_type = config["MODEL"]["TYPE"]

    if name == "pascal_voc":
        return PascalVOC2012(root, split, os.path.join(root, "sam_embeddings", model_type))
    if name == "refuge":
        bbox_iou = dataset_config["BBOX_IOU"][split.upper()]
        return Refuge2(root, split, bbox_iou, os.path.join(root, split, "sam_embeddings", model_type))

    raise ValueError(f"Unknown dataset name: {name}")
