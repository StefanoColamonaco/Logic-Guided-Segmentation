import os
from copy import deepcopy
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide


class SAMWrapper(nn.Module):
    """Box- or point-prompted SAM producing per-class log-probabilities.

    The image and prompt encoders are frozen; only the mask decoder is trained. In training mode the
    output stays at the decoder's low resolution (256 px on the long side) and the weak labels are
    rescaled to match. In eval mode the output is upsampled to the original image size.
    """

    def __init__(self, model_config: dict, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.device = device
        self.model_config = model_config
        self.sam_model = self.__load_sam_model()
        self.is_train = True

        img_size = self.sam_model.image_encoder.img_size
        self.image_transform = ResizeLongestSide(img_size)
        self.label_transform = ResizeLongestSide(img_size // 4)

    def __load_sam_model(self) -> nn.Module:
        model_type = self.model_config["TYPE"]
        registry_type = "vit_b" if model_type == "medsam" else model_type
        sam_model = sam_model_registry[registry_type](checkpoint=self.model_config["PATH"])
        sam_model.image_encoder.eval()
        sam_model.prompt_encoder.eval()
        sam_model.mask_decoder.train()
        sam_model.to(self.device)

        return sam_model

    def to_train(self):
        self.is_train = True
        self.sam_model.mask_decoder.train()

    def to_eval(self):
        self.is_train = False
        self.sam_model.mask_decoder.eval()

    def __prepare_image(self, image: Image.Image) -> Tuple[torch.Tensor, tuple, torch.Size]:
        image = np.array(image.convert("RGB"))
        original_size = image.shape[:2]
        image = self.image_transform.apply_image(image)
        image = torch.as_tensor(image).permute(2, 0, 1).contiguous()[None, ...]

        return image, original_size, image.shape[-2:]

    def __prepare_bboxes(self, bboxes: list, original_size: tuple, transform: ResizeLongestSide) -> torch.Tensor:
        # SAM expects boxes as (x0, y0, x1, y1); ours are stored as (ymin, xmin, ymax, xmax).
        boxes = torch.tensor(
            [[bbox["bbox"][1], bbox["bbox"][0], bbox["bbox"][3], bbox["bbox"][2]] for bbox in bboxes],
            device=self.device,
        )
        return transform.apply_boxes_torch(boxes, original_size)

    def __prepare_scribbles(self, scribbles: list, original_size: tuple, transform: ResizeLongestSide) -> list:
        # apply_coords expects (x, y) while scribbles are stored as (row, col).
        return [
            {
                "scribble": transform.apply_coords(
                    scribble["scribble"][:, [1, 0]], original_size
                )[:, [1, 0]].astype(np.int32).tolist(),
                "tag": scribble["tag"],
            }
            for scribble in scribbles
        ]

    def __resize_label_map(self, label_map: np.ndarray) -> torch.Tensor:
        h, w = label_map.shape[:2]
        target_size = ResizeLongestSide.get_preprocess_shape(h, w, self.label_transform.target_length)
        label_map = np.array(Image.fromarray(label_map).resize((target_size[1], target_size[0]), Image.NEAREST))

        return torch.as_tensor(label_map).long()[None, ...]

    def __prepare_prompt_points(self, scribbles: list, original_size: tuple, num_points: int):
        point_coords = []
        point_labels = []
        tags = []

        for scribble in scribbles:
            coords = np.array(scribble["scribble"])
            if len(coords) == 0:
                continue

            indices = np.linspace(0, len(coords) - 1, num_points, dtype=int)
            sampled_coords = coords[indices][:, [1, 0]]

            point_coords.append(self.image_transform.apply_coords(sampled_coords, original_size))
            point_labels.append([1] * num_points)
            tags.append(scribble["tag"])

        if not point_coords:
            return None, tags

        point_coords = torch.tensor(np.array(point_coords), dtype=torch.float32, device=self.device)
        point_labels = torch.tensor(np.array(point_labels), dtype=torch.float32, device=self.device)
        return (point_coords, point_labels), tags

    def __get_image_embedding(self, image: torch.Tensor, labels: dict) -> torch.Tensor:
        if "sam_encoder_outputs" in labels:
            return labels["sam_encoder_outputs"].to(self.device)

        with torch.no_grad():
            image = self.sam_model.preprocess(image.to(self.device))
            image_embedding = self.sam_model.image_encoder(image)

        os.makedirs(os.path.dirname(labels["embedding_path"]), exist_ok=True)
        torch.save(image_embedding.detach().cpu(), labels["embedding_path"])

        return image_embedding

    def forward_single(self, pil_image: Image.Image, labels: dict) -> Tuple[torch.Tensor, dict]:
        image, original_size, transformed_size = self.__prepare_image(pil_image)
        image_embedding = self.__get_image_embedding(image, labels)

        prompt_type = self.model_config.get("PROMPT_TYPE", "bboxes")
        if prompt_type == "bboxes":
            prompt_boxes = self.__prepare_bboxes(labels["bboxes"], original_size, self.image_transform)
            prompt_points = None
            tags = [bbox["tag"] for bbox in labels["bboxes"]]
        elif prompt_type == "scribbles":
            prompt_boxes = None
            num_points = self.model_config.get("NUM_PROMPT_POINTS", 10)
            prompt_points, tags = self.__prepare_prompt_points(labels["scribbles"], original_size, num_points)
        else:
            raise ValueError(f"Unknown PROMPT_TYPE: {prompt_type}")

        transformed_labels = deepcopy(labels)
        transformed_boxes = self.__prepare_bboxes(labels["bboxes"], original_size, self.label_transform)
        transformed_labels["bboxes"] = [
            {
                "bbox": transformed_box[[1, 0, 3, 2]].to(torch.int32).tolist(),
                "tag": bbox["tag"],
            }
            for transformed_box, bbox in zip(transformed_boxes, labels["bboxes"])
        ]
        transformed_labels["scribbles"] = self.__prepare_scribbles(
            labels["scribbles"], original_size, self.label_transform
        )
        transformed_labels["segmentation"] = self.__resize_label_map(np.array(labels["segmentation"]))
        transformed_labels["oversegmentation"] = self.__resize_label_map(
            labels["oversegmentation"].astype(np.int32)
        )

        with torch.no_grad():
            sparse_embeddings, dense_embeddings = self.sam_model.prompt_encoder(
                points=prompt_points, boxes=prompt_boxes, masks=None
            )

        decode_args = {
            "image_embeddings": image_embedding,
            "image_pe": self.sam_model.prompt_encoder.get_dense_pe(),
            "sparse_prompt_embeddings": sparse_embeddings,
            "dense_prompt_embeddings": dense_embeddings,
            "multimask_output": False,
        }
        with torch.set_grad_enabled(self.is_train):
            low_res_masks, _ = self.sam_model.mask_decoder(**decode_args)

        # One mask per prompt. The background logit is fixed at 0 and every class takes the
        # maximum logit over its prompts; classes without a prompt get -inf.
        masks = low_res_masks.squeeze(1)
        num_classes = self.model_config["N_CLASSES"]
        mask_logits = torch.full(
            (num_classes, masks.shape[1], masks.shape[2]), float("-inf"), device=self.device
        )
        mask_logits[0, :, :] = 0
        for mask, tag in zip(masks, tags):
            mask_logits[tag] = torch.max(mask_logits[tag].clone(), mask)

        log_probs = torch.log_softmax(mask_logits, dim=0).unsqueeze(0)

        if not self.is_train:
            log_probs = self.sam_model.postprocess_masks(log_probs, transformed_size, original_size)
            log_probs[log_probs.isnan()] = float("-inf")

        return log_probs, transformed_labels

    def forward(self, batch_input: list, batch_labels: list) -> Tuple[list, list]:
        batch_log_probs = []
        batch_transformed_labels = []
        for image, labels in zip(batch_input, batch_labels):
            log_probs, transformed_labels = self.forward_single(image, labels)
            batch_log_probs.append(log_probs)
            batch_transformed_labels.append(transformed_labels)

        return batch_log_probs, batch_transformed_labels
