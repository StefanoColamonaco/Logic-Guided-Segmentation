# Weakly Supervised Segmentation as Semantic-Based Regularization

Stefano Colamonaco<sup>1</sup>, Andrei-Bogdan Florea<sup>2</sup>, Jaron Maene<sup>1</sup>
<br>
<sup>1</sup>KU Leuven &nbsp; <sup>2</sup>Apixa

**WACV 2027**

<p align="center">
  <img src="assets/overview.png" width="85%" alt="Two-stage pipeline: logic-guided SAM fine-tuning followed by training a segmentation network on the resulting pseudo-labels">
</p>

This repository contains the code for the paper. We treat weakly supervised semantic segmentation as differentiable fuzzy logic: weak annotations (bounding boxes, scribbles, points) and structural priors (smoothness, superpixel boundaries, shape) are written as logical constraints over pixel labels. Their product t-norm relaxation gives a single loss that fine-tunes the mask decoder of SAM. The fine-tuned SAM then generates pseudo-labels, on which a standard prompt-free network (DeepLabV2 or Mask2Former) is trained.

## Installation

The code is tested with Python 3.12. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/StefanoColamonaco/Logic-Guided-Segmentation.git
cd Logic-Guided-Segmentation
uv sync --extra crf
source .venv/bin/activate
```

Or with pip:

```bash
pip install -r requirements.txt
pip install -r requirements-crf.txt
```

The `crf` extra (`requirements-crf.txt`) installs [pydensecrf](https://github.com/lucasb-eyer/pydensecrf), which is only needed for DenseCRF post-processing of DeepLabV2.

### SAM checkpoints

Stage 1 starts from SAM ViT-H for Pascal VOC and from MedSAM ViT-B for REFUGE2:

```bash
mkdir -p sam_weights
wget -P sam_weights https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

Download `medsam_vit_b.pth` as described in the [MedSAM repository](https://github.com/bowang-lab/MedSAM) and place it in `sam_weights/`. The paths are set by `MODEL.PATH` in the configs.

## Data

### Pascal VOC 2012

The training set is the usual SBD-augmented split (10,582 images). The code expects:

```
data/pascal_voc_2012/
├── train.txt          # 10,582 image ids (train_aug)
├── val.txt            # 1,449 image ids
├── images/            # <id>.jpg
├── segmentations/     # <id>.png, class indices with 255 as ignore
├── annotations/       # <id>.xml, bounding boxes in VOC format
└── scribbles/         # <id>.xml, ScribbleSup scribbles
```

- `images/` and `annotations/`: `JPEGImages/` and `Annotations/` from the [VOC2012 trainval release](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/).
- `segmentations/`: the augmented masks (`SegmentationClassAug`) built from [SBD](http://home.bharathh.info/pubs/codes/SBD/download.html). They are used for evaluation and model selection only.
- `scribbles/`: the [ScribbleSup](https://jifengdai.org/downloads/scribble_sup/) annotations for Pascal VOC.

Two caches are written next to the data on first use: `oversegmentations/` (quickshift superpixels) and `sam_embeddings/<model type>/` (SAM image embeddings, about 4 MB per image). The first epoch is therefore slower than the following ones.

For the official test set, download the VOC2012 test images from the [evaluation server](http://host.robots.ox.ac.uk:8080/).

### REFUGE2

Download [REFUGE2](https://refuge.grand-challenge.org/) and arrange it as:

```
data/REFUGE2/
├── train/{images,mask}/
├── val/{images,mask}/
└── test/{images,mask}/
```

REFUGE2 only provides dense masks, so the weak labels are derived from them:

```bash
python -m datasets_preparation.prepare_refuge2 --root data/REFUGE2
```

For every split this writes superpixels (`oversegmentations/`), three random points per optic disc and cup region plus three background points (`scribbles/`), and one box per region at IoU 0.5, 0.75 and 1.0 with the tight box (`bbox_<iou>/`). Training uses tight boxes; validation and test use the 0.75 boxes, set by `DATASET.BBOX_IOU` in `configs/refuge.yml`.

## Usage

Run all commands from the repository root.

### Stage 1: logic-guided SAM fine-tuning

```bash
python train.py --config configs/pascal.yml
```

Each run creates `experiments/pascal/<timestamp>/` with a copy of the config, TensorBoard logs and `model_best.pth`, selected by validation mIoU. To evaluate the fine-tuned model and write the pseudo-labels for stage 2:

```bash
python test.py --config configs/pascal.yml --checkpoint experiments/pascal/<timestamp>/model_best.pth
python sam_predict.py --config configs/pascal.yml --checkpoint experiments/pascal/<timestamp>/model_best.pth
```

`test.py` evaluates on `TEST_SETUP.SPLIT` (the training set for Pascal VOC, the test set for REFUGE2) and also reports Dice on REFUGE2. `sam_predict.py` writes one PNG per image to `PREDICT.OUTPUT_DIR`, e.g. `predictions/pascal_train/`. For REFUGE2, use `configs/refuge.yml`.

### Stage 2: training on pseudo-labels

DeepLabV2 (ResNet-101) on Pascal VOC:

```bash
python -m deeplabv2.train --config configs/deeplabv2_pascal.yml
python -m deeplabv2.test --config configs/deeplabv2_pascal.yml \
    --checkpoint experiments/deeplabv2_pascal/best_model.pth --crf
```

Mask2Former (Swin-L) on Pascal VOC and REFUGE2:

```bash
python -m mask2former.train --config configs/mask2former_pascal.yml
python -m mask2former.test --config configs/mask2former_pascal.yml \
    --checkpoint experiments/mask2former_pascal/best_model.pth

python -m mask2former.train --config configs/mask2former_refuge.yml
python -m mask2former.test --config configs/mask2former_refuge.yml \
    --checkpoint experiments/mask2former_refuge/latest_model.pth --split test
```

On Pascal VOC, 10% of the pseudo-labelled training set is held out for model selection (`TRAIN.VAL_SPLIT_RATIO`), and `test` evaluates on the val split against ground truth. The REFUGE2 config has no held-out set, so only `latest_model.pth` is saved.

To submit to the Pascal VOC evaluation server, write the test-set predictions and archive them:

```bash
python -m deeplabv2.predict_voc_test --config configs/deeplabv2_pascal.yml \
    --checkpoint experiments/deeplabv2_pascal/best_model.pth --voc-root data/VOC2012_test --crf
tar -czf results.tgz -C predictions/voc_test_deeplabv2 results
```

`mask2former.predict_voc_test` works the same way, without `--crf`.

## Constraints

Constraints are selected with `TRAIN_SETUP.CONSTRAINTS` and summed with equal weights.

| Name | Paper | Meaning |
|---|---|---|
| `scribbles` | φ<sub>scribbles</sub> | Scribbled pixels take the class of their scribble. |
| `bboxes` | φ<sub>bbox</sub> | Every row and column of a box contains a pixel of its class. |
| `background` | φ<sub>background</sub> | Pixels outside all boxes are background. |
| `neighbours` | φ<sub>neighborhood</sub> | Every pixel shares its class with at least one neighbour. |
| `filling` | φ<sub>fill</sub> | A pixel whose neighbours all share a class takes that class. |
| `superpixel_border` | φ<sub>borders</sub> | Adjacent pixels in the same superpixel take the same class. |
| `corner` | φ<sub>corners</sub> | Box pixels outside the inscribed ellipse do not take the box class (REFUGE2). |

The ablation in the paper is obtained by removing one entry at a time. `configs/pascal_scribbles.yml` covers the scribble-only setting, where SAM is prompted with points sampled along each scribble instead of boxes.

A constraint receives the per-pixel log-probabilities and the weak labels of an image and returns a function of the logic. During training it is evaluated with `LogprobsLogic`, which implements the product t-norm in log space. A new constraint subclasses `Constraint`, for example:

```python
class ForegroundConstraint(Constraint):
    """Some pixel in the image is not background."""

    def get_constraint(self, log_probs, labels):
        # log_probs: (1, C, H, W) log-probabilities at SAM's 256 px output resolution
        return lambda logic: logic.EXIS_AGG(logic.NOT(log_probs[:, 0]).flatten())
```

and is registered in `AVAILABLE_CONSTRAINTS` in `constraints/all_constraints.py`.

## Repository structure

```
configs/                    experiment configs for both stages
constraints/                one module per logical constraint
differentiable_logics/      log-space product t-norm semantics
networks/sam_wrapper.py     SAM / MedSAM with a trainable mask decoder
parsing/                    Pascal VOC and REFUGE2 datasets with weak labels
datasets_preparation/       REFUGE2 weak-label generation
deeplabv2/, mask2former/    stage-2 networks
train.py, test.py           stage-1 training and evaluation
sam_predict.py              pseudo-label generation
```

## Citation

```bibtex
@inproceedings{colamonaco2027weakly,
  title     = {Weakly Supervised Segmentation as Semantic-Based Regularization},
  author    = {Colamonaco, Stefano and Florea, Andrei-Bogdan and Maene, Jaron},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements

This code builds on [Segment Anything](https://github.com/facebookresearch/segment-anything), [MedSAM](https://github.com/bowang-lab/MedSAM), the Mask2Former implementation in [Hugging Face Transformers](https://github.com/huggingface/transformers) and [pydensecrf](https://github.com/lucasb-eyer/pydensecrf). Scribbles for Pascal VOC come from [ScribbleSup](https://jifengdai.org/downloads/scribble_sup/).

## License

The code is released under the [MIT License](LICENSE). Model weights and datasets are subject to their own licenses.
