import os
import random

import numpy as np
import torch
from PIL import Image
from yaml import safe_load


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return safe_load(f)


def get_device(config: dict) -> torch.device:
    if "DEVICE" in config:
        return torch.device(config["DEVICE"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True


def read_split(path: str) -> list:
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def voc_palette() -> list:
    """Pascal VOC colour map as a flat [r0, g0, b0, r1, g1, b1, ...] list of 256 colours."""
    palette = []
    for i in range(256):
        r = g = b = 0
        idx = i
        for j in range(8):
            r |= ((idx >> 0) & 1) << (7 - j)
            g |= ((idx >> 1) & 1) << (7 - j)
            b |= ((idx >> 2) & 1) << (7 - j)
            idx >>= 3
        palette.extend((r, g, b))
    return palette


def colorize(mask: np.ndarray) -> np.ndarray:
    return np.array(voc_palette(), dtype=np.uint8).reshape(-1, 3)[mask]


def save_indexed_png(mask: np.ndarray, path: str):
    image = Image.fromarray(mask.astype(np.uint8))
    image.putpalette(voc_palette())
    image.save(path)
