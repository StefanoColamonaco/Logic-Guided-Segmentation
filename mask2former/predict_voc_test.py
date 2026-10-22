import argparse
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor

from mask2former.train import load_model
from utils.utils import get_device, load_config, read_split, save_indexed_png


class VOCTestDataset(Dataset):
    def __init__(self, voc_root: str, processor: AutoImageProcessor):
        self.voc_root = voc_root
        self.processor = processor
        self.names = read_split(os.path.join(voc_root, "ImageSets", "Segmentation", "test.txt"))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        image = Image.open(os.path.join(self.voc_root, "JPEGImages", f"{name}.jpg")).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        return {"pixel_values": pixel_values, "name": name, "target_size": image.size[::-1]}


def collate_fn(batch: list) -> dict:
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "names": [item["name"] for item in batch],
        "target_sizes": [item["target_size"] for item in batch],
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Write Mask2Former predictions on the Pascal VOC 2012 test set.")
    parser.add_argument("--config", type=str, required=True, help="Path to the Mask2Former config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model weights.")
    parser.add_argument("--voc-root", type=str, required=True, help="VOC2012 test directory (with JPEGImages/ and ImageSets/).")
    parser.add_argument("--out-dir", type=str, default="./predictions/voc_test_mask2former")
    return parser.parse_args()


def predict(config: dict, checkpoint: str, voc_root: str, out_dir: str):
    device = get_device(config)
    model = load_model(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    # Directory layout expected by the evaluation server.
    results_dir = os.path.join(out_dir, "results", "VOC2012", "Segmentation", "comp6_test_cls")
    os.makedirs(results_dir, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(config["MODEL"]["NAME"])
    loader = DataLoader(
        VOCTestDataset(voc_root, processor), batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_fn
    )
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting"):
            outputs = model(pixel_values=batch["pixel_values"].to(device))
            predicted_maps = processor.post_process_semantic_segmentation(outputs, target_sizes=batch["target_sizes"])
            for name, pred_map in zip(batch["names"], predicted_maps):
                save_indexed_png(pred_map.cpu().numpy(), os.path.join(results_dir, f"{name}.png"))

    print(f"Predictions written to {results_dir}")


if __name__ == "__main__":
    args = parse_args()
    predict(load_config(args.config), args.checkpoint, args.voc_root, args.out_dir)
