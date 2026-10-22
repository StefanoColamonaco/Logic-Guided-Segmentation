import argparse
import os

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

from mask2former.dataset import Mask2FormerDataset, collate_fn
from utils.dice import DiceScore
from utils.miou import MIoUScore
from utils.utils import get_device, load_config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train Mask2Former on pseudo-labels (stage 2).")
    parser.add_argument("--config", type=str, required=True, help="Path to the Mask2Former config.")
    parser.add_argument("--dry-run", action="store_true", help="Run a few iterations of one epoch.")
    return parser.parse_args()


def load_model(config: dict) -> Mask2FormerForUniversalSegmentation:
    return Mask2FormerForUniversalSegmentation.from_pretrained(
        config["MODEL"]["NAME"],
        num_labels=config["MODEL"]["N_CLASSES"],
        ignore_mismatched_sizes=True,
    )


def validate(model, processor, loader, device, n_classes, dry_run=False):
    model.eval()
    miou_score = MIoUScore(n_classes, ignore_class=255, device=device)
    dice_score = DiceScore(n_classes, ignore_class=255, device=device)

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Validating")):
            if dry_run and i > 2:
                break

            outputs = model(pixel_values=batch["pixel_values"].to(device))
            original_masks = batch["original_masks"]
            predicted_maps = processor.post_process_semantic_segmentation(
                outputs, target_sizes=[tuple(mask.shape[:2]) for mask in original_masks]
            )

            for pred_map, gt_mask in zip(predicted_maps, original_masks):
                pred_map = pred_map.to(device).unsqueeze(0)
                gt_mask = gt_mask.to(device).unsqueeze(0)
                miou_score.update(pred_map, gt_mask)
                dice_score.update(pred_map, gt_mask)

    miou, ious = miou_score.compute()
    mdice, dices = dice_score.compute()
    return miou, ious, mdice, dices


def print_metrics(miou, ious, mdice, dices):
    print(f"mIoU: {miou:.4f}")
    print(f"Per-class IoU: {[(i, round(iou, 4)) for i, iou in enumerate(ious.tolist())]}")
    print(f"mDice: {mdice:.4f}")
    print(f"Per-class Dice: {[(i, round(d, 4)) for i, d in enumerate(dices.tolist())]}")


def train(config: dict, dry_run: bool = False):
    seed = config.get("SEED", 0)
    seed_everything(seed, deterministic=False)
    device = get_device(config)

    model = load_model(config).to(device)
    processor = AutoImageProcessor.from_pretrained(config["MODEL"]["NAME"])

    train_config = config["TRAIN"]
    base_lr = train_config["LR"]
    backbone_params = [p for name, p in model.named_parameters() if "pixel_level_module.encoder" in name]
    head_params = [p for name, p in model.named_parameters() if "pixel_level_module.encoder" not in name]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": base_lr * train_config.get("BACKBONE_LR_MULT", 0.1)},
            {"params": head_params, "lr": base_lr},
        ],
        weight_decay=train_config["WEIGHT_DECAY"],
    )

    dataset_config = config["DATASET"]
    train_dataset = Mask2FormerDataset(
        dataset_name=dataset_config["NAME"],
        root=dataset_config["ROOT"],
        split=dataset_config["SPLIT"],
        mask_root=dataset_config.get("MASK_ROOT"),
        processor_name=config["MODEL"]["NAME"],
    )

    val_split_ratio = train_config.get("VAL_SPLIT_RATIO")
    if val_split_ratio:
        # Hold out part of the pseudo-labelled training set for model selection.
        val_size = int(len(train_dataset) * val_split_ratio)
        generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(
            train_dataset, [len(train_dataset) - val_size, val_size], generator=generator
        )
    elif "VAL" in dataset_config:
        val_dataset = Mask2FormerDataset(
            dataset_name=dataset_config["NAME"],
            root=dataset_config["ROOT"],
            split="val",
            mask_root=dataset_config["VAL"]["MASK_ROOT"],
            processor_name=config["MODEL"]["NAME"],
        )
    else:
        val_dataset = None

    train_loader = DataLoader(
        train_dataset, batch_size=train_config["BATCH_SIZE"], shuffle=True, num_workers=4, collate_fn=collate_fn
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn)
        if val_dataset
        else None
    )

    epochs = 1 if dry_run else train_config["EPOCHS"]
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=epochs * len(train_loader), power=0.9)

    log_dir = config["OUTPUT"]["DIR"]
    os.makedirs(log_dir, exist_ok=True)
    best_miou = 0.0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
        for step, batch in enumerate(pbar):
            if dry_run and step > 2:
                break

            optimizer.zero_grad()
            outputs = model(
                pixel_values=batch["pixel_values"].to(device),
                mask_labels=[labels.to(device) for labels in batch["mask_labels"]],
                class_labels=[labels.to(device) for labels in batch["class_labels"]],
            )
            outputs.loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += outputs.loss.item()
            pbar.set_postfix({"loss": outputs.loss.item()})

        print(f"Epoch {epoch + 1} Loss: {epoch_loss / len(train_loader)}")

        if val_loader:
            miou, ious, mdice, dices = validate(
                model, processor, val_loader, device, config["MODEL"]["N_CLASSES"], dry_run=dry_run
            )
            print_metrics(miou, ious, mdice, dices)

            if miou > best_miou:
                best_miou = miou
                torch.save(model.state_dict(), os.path.join(log_dir, "best_model.pth"))

        torch.save(model.state_dict(), os.path.join(log_dir, "latest_model.pth"))


if __name__ == "__main__":
    args = parse_args()
    train(load_config(args.config), dry_run=args.dry_run)
