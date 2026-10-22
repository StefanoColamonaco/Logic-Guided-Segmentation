import argparse
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from networks.sam_wrapper import SAMWrapper
from parsing.base import collate_fn
from parsing.datasets import get_dataset
from utils.utils import get_device, load_config, save_indexed_png


def parse_args():
    parser = argparse.ArgumentParser(description="Generate pseudo-labels with a fine-tuned SAM checkpoint.")
    parser.add_argument("--config", required=True, type=str, help="Path to the experiment config.")
    parser.add_argument("--checkpoint", required=True, type=str, help="Path to model_best.pth from train.py.")
    return parser.parse_args()


def predict(config: dict, checkpoint: str):
    device = get_device(config)
    model = SAMWrapper(config["MODEL"], device=device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model.to_eval()

    split = config["PREDICT"]["SPLIT"]
    output_dir = config["PREDICT"]["OUTPUT_DIR"]
    os.makedirs(output_dir, exist_ok=True)
    print(f"Writing pseudo-labels for split '{split}' to {output_dir}")

    dataloader = DataLoader(
        get_dataset(config, split), batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_fn
    )
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            batch_log_probs, _ = model(images, labels)
            for log_probs, label in zip(batch_log_probs, labels):
                pred = torch.argmax(log_probs, dim=1).squeeze(0)
                save_indexed_png(pred.cpu().numpy(), os.path.join(output_dir, f"{label['image_name']}.png"))


if __name__ == "__main__":
    args = parse_args()
    predict(load_config(args.config), args.checkpoint)
