import numpy as np
import torch
import torch.nn.functional as F

from deeplabv2.dataset import IMAGENET_MEAN, IMAGENET_STD
from utils.crf import DenseCRF

SCALES = (0.5, 0.75, 1.0, 1.25, 1.5)


def multiscale_logits(model: torch.nn.Module, images: torch.Tensor, scales=SCALES) -> torch.Tensor:
    """Runs the model on rescaled copies of `images` and fuses the logits by taking the maximum."""
    h, w = images.shape[-2:]
    logits = []
    for scale in scales:
        scaled = F.interpolate(images, size=(int(h * scale), int(w * scale)), mode="bilinear", align_corners=True)
        logits.append(F.interpolate(model(scaled), size=(h, w), mode="bilinear", align_corners=True))
    return torch.stack(logits, dim=0).max(dim=0)[0]


def crf_predict(crf: DenseCRF, image: torch.Tensor, logits: torch.Tensor) -> np.ndarray:
    """Refines the prediction for a single normalized (C, H, W) image with a DenseCRF."""
    probs = np.ascontiguousarray(torch.softmax(logits, dim=1)[0].cpu().numpy())
    rgb = (image.permute(1, 2, 0).cpu().numpy() * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)) * 255
    rgb = np.ascontiguousarray(rgb.clip(0, 255).astype(np.uint8))
    return np.argmax(crf(rgb, probs), axis=0)
