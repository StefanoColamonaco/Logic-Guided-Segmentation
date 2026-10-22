"""Derives weak labels for REFUGE2 from its dense masks.

For every split this writes, next to `images/` and `mask/`:
  oversegmentations/  quickshift superpixels (.npy)
  scribbles/          3 random points per optic disc/cup region and 3 background points (.xml)
  bbox_<iou>/         one box per region, enlarged around its centre to the given IoU with the tight box (.xml)
"""

import argparse
import os
import xml.etree.ElementTree as ET
from multiprocessing import Pool, cpu_count
from xml.dom import minidom

import numpy as np
from PIL import Image
from skimage.measure import label, regionprops
from skimage.segmentation import quickshift
from tqdm import tqdm

from parsing.refuge import find_refuge_mask

# REFUGE2 grey levels.
CLASS_VALUES = [(0, "Cup"), (128, "Disc"), (255, "Background")]
MIN_REGION_AREA = 10
POINTS_PER_REGION = 3


def enlarge_bbox(bbox: tuple, target_iou: float) -> list:
    """Scales a (minr, minc, maxr, maxc) box around its centre so that IoU(original, new) = target_iou."""
    minr, minc, maxr, maxc = bbox
    height = maxr - minr
    width = maxc - minc
    center_y = minr + height / 2.0
    center_x = minc + width / 2.0

    scale = np.sqrt(1.0 / target_iou)
    new_height = height * scale
    new_width = width * scale

    return [
        int(center_y - new_height / 2.0),
        int(center_x - new_width / 2.0),
        int(center_y + new_height / 2.0),
        int(center_x + new_width / 2.0),
    ]


def sample_points(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if len(coords) < POINTS_PER_REGION:
        return coords
    return coords[rng.choice(len(coords), POINTS_PER_REGION, replace=False)]


def to_xml(filename: str, shape: tuple, boxes: list = (), scribbles: list = ()) -> str:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = "REFUGE2"
    ET.SubElement(root, "filename").text = filename

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(shape[1])
    ET.SubElement(size, "height").text = str(shape[0])
    ET.SubElement(size, "depth").text = "3"

    for class_name, bbox in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = class_name
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(max(0, bbox[1]))
        ET.SubElement(bndbox, "ymin").text = str(max(0, bbox[0]))
        ET.SubElement(bndbox, "xmax").text = str(min(shape[1], bbox[3]))
        ET.SubElement(bndbox, "ymax").text = str(min(shape[0], bbox[2]))

    for class_name, points in scribbles:
        polygon = ET.SubElement(root, "polygon")
        ET.SubElement(polygon, "tag").text = class_name
        for row, col in points:
            point = ET.SubElement(polygon, "point")
            ET.SubElement(point, "X").text = str(col)
            ET.SubElement(point, "Y").text = str(row)

    return minidom.parseString(ET.tostring(root)).toprettyxml(indent="    ")


def process_image(task: tuple):
    index, subset_dir, filename, ious, seed = task
    name = os.path.splitext(filename)[0]
    rng = np.random.default_rng([seed, index])

    image = np.array(Image.open(os.path.join(subset_dir, "images", filename)).convert("RGB"))
    mask = np.array(Image.open(find_refuge_mask(subset_dir, filename)))

    superpixels_path = os.path.join(subset_dir, "oversegmentations", f"{name}.npy")
    if not os.path.exists(superpixels_path):
        np.save(superpixels_path, quickshift(image, kernel_size=3, max_dist=6, ratio=0.5))

    boxes = {iou: [] for iou in ious}
    scribbles = []
    for value, class_name in CLASS_VALUES:
        if class_name == "Background":
            scribbles.append((class_name, sample_points(np.argwhere(mask == value), rng)))
            continue

        for region in regionprops(label(mask == value)):
            if region.area < MIN_REGION_AREA:
                continue
            for iou in ious:
                boxes[iou].append((class_name, enlarge_bbox(region.bbox, iou)))
            scribbles.append((class_name, sample_points(region.coords, rng)))

    for iou in ious:
        with open(os.path.join(subset_dir, f"bbox_{iou}", f"{name}.xml"), "w") as f:
            f.write(to_xml(filename, image.shape, boxes=boxes[iou]))

    with open(os.path.join(subset_dir, "scribbles", f"{name}.xml"), "w") as f:
        f.write(to_xml(filename, image.shape, scribbles=scribbles))


def process_split(root: str, split: str, ious: list, seed: int, num_workers: int):
    subset_dir = os.path.join(root, split)
    if not os.path.isdir(subset_dir):
        print(f"Skipping {split}: {subset_dir} not found.")
        return

    for directory in ["oversegmentations", "scribbles"] + [f"bbox_{iou}" for iou in ious]:
        os.makedirs(os.path.join(subset_dir, directory), exist_ok=True)

    filenames = sorted(
        f for f in os.listdir(os.path.join(subset_dir, "images")) if f.endswith((".bmp", ".jpg", ".png"))
    )
    tasks = [(index, subset_dir, filename, ious, seed) for index, filename in enumerate(filenames)]

    print(f"Processing {split}: {len(filenames)} images")
    with Pool(processes=num_workers) as pool:
        list(tqdm(pool.imap_unordered(process_image, tasks), total=len(tasks)))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=str, default="./data/REFUGE2", help="REFUGE2 directory with train/, val/ and test/.")
    parser.add_argument("--ious", type=float, nargs="+", default=[0.5, 0.75, 1.0], help="Box overlaps to generate.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=max(1, int(cpu_count() * 0.8)))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    for split in ["train", "val", "test"]:
        process_split(args.root, split, args.ious, args.seed, args.num_workers)
