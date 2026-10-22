import argparse

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from mask2former.dataset import Mask2FormerDataset, collate_fn
from mask2former.train import load_model, print_metrics, validate
from utils.utils import get_device, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Mask2Former checkpoint against ground truth.")
    parser.add_argument("--config", type=str, required=True, help="Path to the Mask2Former config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model weights.")
    parser.add_argument("--split", type=str, default="val", help="Split to evaluate (REFUGE2: 'val' or 'test').")
    return parser.parse_args()


def test(config: dict, checkpoint: str, split: str):
    device = get_device(config)
    model = load_model(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    dataset_config = config["DATASET"]
    dataset = Mask2FormerDataset(
        dataset_name=dataset_config["NAME"],
        root=dataset_config["ROOT"],
        split=split,
        mask_root=dataset_config.get("VAL", {}).get("MASK_ROOT"),
        processor_name=config["MODEL"]["NAME"],
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_fn)
    processor = AutoImageProcessor.from_pretrained(config["MODEL"]["NAME"])

    print_metrics(*validate(model, processor, loader, device, config["MODEL"]["N_CLASSES"]))


if __name__ == "__main__":
    args = parse_args()
    test(load_config(args.config), args.checkpoint, args.split)
