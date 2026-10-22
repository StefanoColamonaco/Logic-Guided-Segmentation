import argparse
import copy
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from deeplabv2.dataset import DeepLabDataset
from deeplabv2.inference import crf_predict, multiscale_logits
from deeplabv2.model import DeepLabV2
from utils.crf import DenseCRF
from utils.miou import MIoUScore
from utils.utils import get_device, load_config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train DeepLabV2 on pseudo-labels (stage 2).")
    parser.add_argument("--config", type=str, required=True, help="Path to the DeepLabV2 config.")
    parser.add_argument("--crf", action="store_true", help="Apply DenseCRF post-processing during validation.")
    parser.add_argument("--dry-run", action="store_true", help="Run a few iterations of one epoch.")
    return parser.parse_args()


def validate(model, loader, device, n_classes, use_crf=False, dry_run=False):
    model.eval()
    miou_score = MIoUScore(n_classes, ignore_class=255, device=device)
    crf = DenseCRF() if use_crf else None

    with torch.no_grad():
        for i, (images, masks) in enumerate(tqdm(loader, desc="Validating")):
            if dry_run and i > 2:
                break

            logits = multiscale_logits(model, images.to(device))
            if use_crf:
                preds = torch.from_numpy(crf_predict(crf, images[0], logits)).to(device).unsqueeze(0)
            else:
                preds = torch.argmax(logits, dim=1)
            miou_score.update(preds, masks.to(device))

    miou, _ = miou_score.compute()
    return miou


def train(config: dict, use_crf: bool = False, dry_run: bool = False):
    seed = config.get("SEED", 0)
    seed_everything(seed, deterministic=False)
    device = get_device(config)

    n_classes = config["MODEL"]["N_CLASSES"]
    model = DeepLabV2(n_classes=n_classes, output_stride=16).to(device)

    train_config = config["TRAIN"]
    base_lr = train_config["LR"]
    backbone_params = [p for name, p in model.named_parameters() if "layer" in name]
    head_params = [p for name, p in model.named_parameters() if "layer" not in name]
    optimizer = torch.optim.SGD(
        [
            {"params": backbone_params, "lr": base_lr * train_config.get("BACKBONE_LR_MULT", 0.1)},
            {"params": head_params, "lr": base_lr},
        ],
        momentum=train_config.get("MOMENTUM", 0.9),
        weight_decay=train_config["WEIGHT_DECAY"],
    )
    criterion = nn.CrossEntropyLoss(ignore_index=255)

    dataset_config = config["DATASET"]
    train_dataset = DeepLabDataset(
        root=dataset_config["ROOT"],
        split=dataset_config["SPLIT"],
        mask_root=dataset_config.get("MASK_ROOT"),
        augment=True,
    )

    val_split_ratio = train_config.get("VAL_SPLIT_RATIO")
    if val_split_ratio:
        # Hold out part of the pseudo-labelled training set for model selection.
        val_size = int(len(train_dataset) * val_split_ratio)
        generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(
            train_dataset, [len(train_dataset) - val_size, val_size], generator=generator
        )
        val_dataset.dataset = copy.copy(val_dataset.dataset)
        val_dataset.dataset.augment = False
    elif "VAL" in dataset_config:
        val_dataset = DeepLabDataset(root=dataset_config["ROOT"], split="val", mask_root=dataset_config["VAL"]["MASK_ROOT"])
    else:
        val_dataset = None

    train_loader = DataLoader(
        train_dataset, batch_size=train_config["BATCH_SIZE"], shuffle=True, num_workers=4, drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2) if val_dataset else None

    epochs = 1 if dry_run else train_config["EPOCHS"]
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=epochs * len(train_loader), power=0.9)

    log_dir = config["OUTPUT"]["DIR"]
    os.makedirs(log_dir, exist_ok=True)
    best_miou = 0.0

    for epoch in range(epochs):
        model.train()
        model.freeze_bn()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for step, (images, masks) in enumerate(pbar):
            if dry_run and step > 2:
                break

            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), masks.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        print(f"Epoch {epoch + 1} Loss: {epoch_loss / len(train_loader)}")

        if val_loader:
            miou = validate(model, val_loader, device, n_classes, use_crf=use_crf, dry_run=dry_run)
            print(f"Validation mIoU: {miou:.4f}")

            if miou > best_miou:
                best_miou = miou
                torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))
                with open(os.path.join(log_dir, "best_miou.txt"), "w") as f:
                    f.write(str(miou.item()))

        torch.save(model.state_dict(), os.path.join(log_dir, "latest_model.pth"))


if __name__ == "__main__":
    args = parse_args()
    train(load_config(args.config), use_crf=args.crf, dry_run=args.dry_run)
