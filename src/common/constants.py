"""Team T12 official constants from the CSE473 Assignment Card."""
from __future__ import annotations

TEAM_ID = "T12"
IMAGE_SIZE = (64, 64)
NUM_CHANNELS = 3
NUM_CLASSES = 10
DEFAULT_SEED = 473
LABEL_EFFICIENCY_SEEDS = (473, 474, 475)

# Official Team T12 classes (label 0..9, WordNet ID, human-readable class name)
T12_CLASSES: list[dict[str, object]] = [
    {"label": 0, "wnid": "n01667778", "name": "terrapin"},
    {"label": 1, "wnid": "n01855032", "name": "red-breasted merganser"},
    {"label": 2, "wnid": "n02099267", "name": "flat-coated retriever"},
    {"label": 3, "wnid": "n02099429", "name": "curly-coated retriever"},
    {"label": 4, "wnid": "n02115913", "name": "dhole"},
    {"label": 5, "wnid": "n03000684", "name": "chain saw"},
    {"label": 6, "wnid": "n03127747", "name": "crash helmet"},
    {"label": 7, "wnid": "n03496892", "name": "harvester"},
    {"label": 8, "wnid": "n04557648", "name": "water bottle"},
    {"label": 9, "wnid": "n07717556", "name": "butternut squash"},
]

CLASS_NAMES: list[str] = [str(c["name"]) for c in T12_CLASSES]
WNIDS: list[str] = [str(c["wnid"]) for c in T12_CLASSES]
WNID_TO_LABEL: dict[str, int] = {str(c["wnid"]): int(c["label"]) for c in T12_CLASSES}
LABEL_TO_WNID: dict[int, str] = {int(c["label"]): str(c["wnid"]) for c in T12_CLASSES}
