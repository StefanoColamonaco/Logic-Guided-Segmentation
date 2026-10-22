import argparse

import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm

from networks.sam_wrapper import SAMWrapper
from parsing.base import collate_fn
from parsing.datasets import get_dataset
from utils.dice import DiceScore
from utils.miou import MIoUScore
from utils.utils import get_device, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned SAM checkpoint (stage 1).")
    parser.add_argument("--config", required=True, type=str, help="Path to the experiment config.")
    parser.add_argument("--checkpoint", required=True, type=str, help="Path to model_best.pth from train.py.")
    parser.add_argument("--split", type=str, default=None, help="Overrides TEST_SETUP.SPLIT.")
    return parser.parse_args()


def test(config: dict, checkpoint: str, split: str):
    device = get_device(config)
    model = SAMWrapper(config["MODEL"], device=device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model.to_eval()

    dataloader = DataLoader(
        get_dataset(config, split),
        batch_size=config["TEST_SETUP"]["BATCH_SIZE"],
        shuffle=False,
        num_workers=2,
        collate_fn=collate_fn,
    )
    print(f"Testing on split: {split}")

    n_classes = config["MODEL"]["N_CLASSES"]
    is_refuge = config["DATASET"]["NAME"] == "refuge"
    ignore_class = None if is_refuge else 255
    miou_score = MIoUScore(n_classes, ignore_class=ignore_class, device=device)
    dice_score = DiceScore(n_classes, ignore_class=ignore_class, device=device)

    for images, labels in tqdm(dataloader):
        batch_log_probs, _ = model(images, labels)
        for log_probs, label in zip(batch_log_probs, labels):
            pred = torch.argmax(log_probs, dim=1)
            seg_label = pil_to_tensor(label["segmentation"]).to(device=device, dtype=torch.long)
            miou_score.update(pred, seg_label)
            if is_refuge:
                dice_score.update(pred, seg_label)

    miou, ious = miou_score.compute()
    print(f"Mean IoU: {miou:.4f}, Per class IoU: {ious.tolist()}")
    if is_refuge:
        dice, dices = dice_score.compute()
        print(f"Mean Dice: {dice:.4f}, Per class Dice: {dices.tolist()}")


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    test(config, args.checkpoint, args.split or config["TEST_SETUP"]["SPLIT"])
