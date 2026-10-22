import argparse
import os

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from deeplabv2.dataset import IMAGENET_MEAN, IMAGENET_STD
from deeplabv2.inference import crf_predict, multiscale_logits
from deeplabv2.model import DeepLabV2
from utils.crf import DenseCRF
from utils.utils import get_device, load_config, read_split, save_indexed_png


class VOCTestDataset(Dataset):
    def __init__(self, voc_root: str):
        self.voc_root = voc_root
        self.names = read_split(os.path.join(voc_root, "ImageSets", "Segmentation", "test.txt"))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        image = Image.open(os.path.join(self.voc_root, "JPEGImages", f"{name}.jpg")).convert("RGB")
        image = TF.normalize(TF.to_tensor(image), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return image, name


def parse_args():
    parser = argparse.ArgumentParser(description="Write DeepLabV2 predictions on the Pascal VOC 2012 test set.")
    parser.add_argument("--config", type=str, required=True, help="Path to the DeepLabV2 config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to the model weights.")
    parser.add_argument("--voc-root", type=str, required=True, help="VOC2012 test directory (with JPEGImages/ and ImageSets/).")
    parser.add_argument("--out-dir", type=str, default="./predictions/voc_test_deeplabv2")
    parser.add_argument("--crf", action="store_true", help="Apply DenseCRF post-processing.")
    return parser.parse_args()


def predict(config: dict, checkpoint: str, voc_root: str, out_dir: str, use_crf: bool):
    device = get_device(config)
    model = DeepLabV2(n_classes=config["MODEL"]["N_CLASSES"], output_stride=16).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    # Directory layout expected by the evaluation server.
    results_dir = os.path.join(out_dir, "results", "VOC2012", "Segmentation", "comp6_test_cls")
    os.makedirs(results_dir, exist_ok=True)

    crf = DenseCRF() if use_crf else None
    loader = DataLoader(VOCTestDataset(voc_root), batch_size=1, shuffle=False, num_workers=4)
    with torch.no_grad():
        for images, names in tqdm(loader, desc="Predicting"):
            logits = multiscale_logits(model, images.to(device))
            if use_crf:
                pred = crf_predict(crf, images[0], logits)
            else:
                pred = torch.argmax(logits, dim=1)[0].cpu().numpy()
            save_indexed_png(pred, os.path.join(results_dir, f"{names[0]}.png"))

    print(f"Predictions written to {results_dir}")


if __name__ == "__main__":
    args = parse_args()
    predict(load_config(args.config), args.checkpoint, args.voc_root, args.out_dir, args.crf)
