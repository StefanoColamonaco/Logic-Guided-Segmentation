import xml.etree.ElementTree as ET
from typing import Dict, List, Optional


PASCAL_CLASSES = {
    "background": 0,
    "aeroplane": 1,
    "bicycle": 2,
    "bird": 3,
    "boat": 4,
    "bottle": 5,
    "bus": 6,
    "car": 7,
    "cat": 8,
    "chair": 9,
    "cow": 10,
    "diningtable": 11,
    "dog": 12,
    "horse": 13,
    "motorbike": 14,
    "person": 15,
    "pottedplant": 16,
    "sheep": 17,
    "sofa": 18,
    "train": 19,
    "tvmonitor": 20,
}

# ScribbleSup uses shortened names for some Pascal VOC classes.
SCRIBBLESUP_ALIASES = {
    "plane": "aeroplane",
    "monitor": "tvmonitor",
    "table": "diningtable",
    "bike": "bicycle",
    "plant": "pottedplant",
}

REFUGE_CLASSES = {
    "Background": 0,
    "Disc": 1,
    "Cup": 2,
}


class AnnotationXMLParser:
    """Reads boxes from VOC-style <object> entries and scribbles from ScribbleSup-style <polygon> entries.

    Coordinates are returned as (row, col): boxes as [ymin, xmin, ymax, xmax] and scribbles as [[y, x], ...].
    """

    def __init__(self, xml_path: str, classes: Dict[str, int], aliases: Optional[Dict[str, str]] = None):
        self.root = ET.parse(xml_path).getroot()
        self.classes = classes
        self.aliases = aliases or {}

    def get_bboxes(self) -> List[dict]:
        bboxes = []
        for obj in self.root.iter("object"):
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)
            bboxes.append({"tag": self.classes[obj.find("name").text], "bbox": [ymin, xmin, ymax, xmax]})

        return bboxes

    def get_scribbles(self) -> List[dict]:
        scribbles = []
        for polygon in self.root.iter("polygon"):
            tag = polygon.find("tag").text
            scribble = [
                [int(point.find("Y").text), int(point.find("X").text)]
                for point in polygon.iter("point")
            ]
            scribbles.append({"tag": self.classes[self.aliases.get(tag, tag)], "scribble": scribble})

        return scribbles
