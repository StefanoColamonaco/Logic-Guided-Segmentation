import argparse
import gc
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm
from yaml import dump

from constraints.all_constraints import AllConstraints
from differentiable_logics.backend_torch import TorchBackend
from differentiable_logics.logprobs_logic import LogprobsLogic
from networks.sam_wrapper import SAMWrapper
from parsing.base import collate_fn
from parsing.datasets import get_dataset
from utils.average_meter import AverageMeter
from utils.logger import create_logger
from utils.miou import MIoUScore
from utils.utils import colorize, get_device, load_config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Logic-guided fine-tuning of the SAM mask decoder (stage 1).")
    parser.add_argument("--config", required=True, type=str, help="Path to the experiment config.")
    return parser.parse_args()


class Trainer:
    def __init__(self, config_file: str) -> None:
        self.config = load_config(config_file)
        self.train_config = self.config["TRAIN_SETUP"]
        seed_everything(self.train_config.get("SEED", 0))

        current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_dir = os.path.join(self.train_config["EXPERIMENTS_DIR"], current_time)
        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(self.log_dir, "config.yml"), "w") as f:
            dump(self.config, f)

        self.device = get_device(self.config)
        self.model = SAMWrapper(self.config["MODEL"], device=self.device)
        self.all_constraints = AllConstraints(self.train_config["CONSTRAINTS"], self.device, eps=1e-7)
        self.logic = LogprobsLogic(TorchBackend())

        self.optimizer = torch.optim.AdamW(
            self.model.sam_model.mask_decoder.parameters(),
            lr=self.train_config["LEARNING_RATE"],
            weight_decay=self.train_config["WEIGHT_DECAY"],
        )
        self.grad_accum_steps = self.train_config.get("GRAD_ACCUM_STEPS", 1)

        dataset_name = self.config["DATASET"]["NAME"]
        train_dataset = get_dataset(self.config, "train")
        if dataset_name == "pascal_voc":
            # Model selection uses a fixed slice of the training set so that the val split stays unseen.
            valid_dataset = Subset(train_dataset, range(5000, 6000))
        else:
            valid_dataset = get_dataset(self.config, "val")
        self.ignore_class = 255 if dataset_name == "pascal_voc" else None

        batch_size = self.train_config["BATCH_SIZE"]
        self.train_dataloader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn
        )
        self.valid_dataloader = DataLoader(
            valid_dataset, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn
        )

    def __save_checkpoint(self, miou: torch.Tensor, ious: torch.Tensor) -> None:
        torch.save(self.model.state_dict(), os.path.join(self.log_dir, "model_best.pth"))

        with open(os.path.join(self.log_dir, "val_metrics.txt"), "w") as f:
            f.write(f"Mean IoU: {miou}\n")
            f.write("Per class IoU:\n")
            for idx, iou in enumerate(ious):
                f.write(f"{idx}: {iou}\n")

    def __get_seg_labels(self, labels: list) -> list:
        return [
            pil_to_tensor(label["segmentation"]).to(device=self.device, dtype=torch.long)
            for label in labels
        ]

    def __train_step(self, step: int, images: list, labels: list) -> torch.Tensor:
        log_probs, transformed_labels = self.model(images, labels)

        loss = self.all_constraints.compute_loss(log_probs, transformed_labels, self.logic)
        if hasattr(loss, "requires_grad") and loss.requires_grad:
            loss.backward()

        if (step + 1) % self.grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        return loss

    def __train_epoch(self, epoch: int) -> str:
        self.model.to_train()
        losses = AverageMeter()

        loop = tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader))
        for step, (images, labels) in loop:
            loss = self.__train_step(step, images, labels)
            losses.update(loss.item(), len(labels))

            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(loss=losses.avg)

            global_steps = self.writer_dict["train_global_steps"]
            if global_steps % 25 == 0:
                self.writer_dict["writer"].add_scalar("train/loss", losses.val, global_steps)
            self.writer_dict["train_global_steps"] += 1

            if (step + 1) % 100 == 0:
                del loss
                torch.cuda.empty_cache()
                gc.collect()

        return f"Train Epoch {epoch} loss:{losses.avg:.4f}"

    def __save_sample_prediction(self, epoch: int, image, label: dict, seg_label: torch.Tensor, pred: torch.Tensor):
        _, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(image, interpolation="nearest")

        annotated = seg_label[0].cpu().numpy()
        annotated[annotated == 255] = 0
        for bbox in label["bboxes"]:
            ymin, xmin, ymax, xmax = bbox["bbox"]
            annotated[ymin, xmin:xmax] = 2
            annotated[ymax - 1, xmin:xmax] = 2
            annotated[ymin:ymax, xmin] = 2
            annotated[ymin:ymax, xmax - 1] = 2
        for scribble in label["scribbles"]:
            for coord in scribble["scribble"]:
                annotated[coord[0], coord[1]] = 3
        ax[1].imshow(annotated, interpolation="nearest")
        ax[2].imshow(pred[0].cpu(), interpolation="nearest")

        pred_dir = os.path.join(self.log_dir, "valid_predictions")
        os.makedirs(pred_dir, exist_ok=True)
        plt.savefig(os.path.join(pred_dir, f"epoch_{epoch}_sample.png"))
        plt.close()

    def __validate(self, epoch: int, show_pred: bool = False) -> tuple:
        miou_score = MIoUScore(self.config["MODEL"]["N_CLASSES"], ignore_class=self.ignore_class, device=self.device)

        self.model.to_eval()
        with torch.no_grad():
            for images, labels in tqdm(self.valid_dataloader):
                seg_labels = self.__get_seg_labels(labels)
                batch_log_probs, _ = self.model(images, labels)
                preds = [torch.argmax(log_probs, dim=1) for log_probs in batch_log_probs]

                for pred, seg_label in zip(preds, seg_labels):
                    miou_score.update(pred, seg_label)

                if show_pred:
                    self.__save_sample_prediction(epoch, images[0], labels[0], seg_labels[0], preds[0])
                    show_pred = False

        miou, ious = miou_score.compute()
        valid_result = f"Valid Epoch {epoch} Mean IoU: {miou:.4f}, Per class IoU: {ious.tolist()}"

        writer = self.writer_dict["writer"]
        global_steps = self.writer_dict["valid_global_steps"]
        writer.add_scalar("valid/mean_iou", miou, global_steps)
        for idx, iou in enumerate(ious):
            writer.add_scalar(f"valid/class_{idx}_iou", iou, global_steps)

        image = np.asarray(images[0])
        mask = colorize(preds[0][0].cpu().numpy().astype(np.uint8))
        blend = ((image.astype(np.float32) + mask) / 2).astype(np.uint8)
        writer.add_image("valid/image_1_mask", mask, global_steps, dataformats="HWC")
        writer.add_image("valid/image_2_blend", blend, global_steps, dataformats="HWC")

        self.writer_dict["valid_global_steps"] += 1
        writer.flush()

        return valid_result, miou, ious

    def train(self) -> None:
        best_miou = 0.0
        show_pred = self.train_config["SHOW_PRED"]

        logger, tensorboard_log_dir = create_logger(self.log_dir)
        self.writer_dict = {
            "writer": SummaryWriter(log_dir=tensorboard_log_dir, flush_secs=5),
            "train_global_steps": 0,
            "valid_global_steps": 0,
        }
        self.all_constraints.set_writer_dict(self.writer_dict)

        valid_result, _, _ = self.__validate(-1, show_pred=show_pred)
        logger.info(valid_result)

        for epoch in range(self.train_config["EPOCHS"]):
            logger.info(f"Training epoch {epoch}")
            logger.info(self.__train_epoch(epoch))

            if (epoch + 1) % self.train_config["VALID_EVERY"] == 0:
                valid_result, miou, ious = self.__validate(epoch, show_pred=show_pred)
                logger.info(valid_result)

                if miou > best_miou:
                    best_miou = miou
                    logger.info(f"New best mean IoU: {best_miou:.4f}")
                    self.__save_checkpoint(miou, ious)

            self.writer_dict["writer"].flush()

        logger.info(f"Best mean IoU: {best_miou:.4f}")
        self.writer_dict["writer"].close()


if __name__ == "__main__":
    args = parse_args()
    Trainer(args.config).train()
