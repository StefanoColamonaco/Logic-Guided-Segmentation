import argparse

import torch
from torch.utils.data import DataLoader

from deeplabv2.dataset import DeepLabDataset
from deeplabv2.model import DeepLabV2
from deeplabv2.train import validate
from utils.utils import get_device, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a DeepLabV2 checkpoint against ground truth.")
    parser.add_argument("--config", type=str, required=True, help="Path to the DeepLabV2 config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model weights.")
    parser.add_argument("--split", type=str, default="val", help="Pascal VOC split to evaluate.")
    parser.add_argument("--crf", action="store_true", help="Apply DenseCRF post-processing.")
    return parser.parse_args()


def test(config: dict, checkpoint: str, split: str, use_crf: bool):
    device = get_device(config)
    n_classes = config["MODEL"]["N_CLASSES"]

    model = DeepLabV2(n_classes=n_classes, output_stride=16).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    dataset = DeepLabDataset(
        root=config["DATASET"]["ROOT"],
        split=split,
        mask_root=config["DATASET"]["VAL"]["MASK_ROOT"],
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    miou = validate(model, loader, device, n_classes, use_crf=use_crf)
    print(f"mIoU ({split}, CRF {'on' if use_crf else 'off'}): {miou:.4f}")


if __name__ == "__main__":
    args = parse_args()
    test(load_config(args.config), args.checkpoint, args.split, args.crf)
