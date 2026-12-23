"""CIFAR-100 class names, superclasses and a hand-made ImageNet name-overlap table.

HAND_OVERLAP is a manual judgment written from memory of the ImageNet-1k label list. It is a
secondary signal only: scripts/class_overlap.py checks every ImageNet name listed here against
the real label list shipped with timm and reports any that do not exist. The primary overlap
measure is computed from the pretrained ImageNet head on CIFAR-100 training images.
"""
from __future__ import annotations

SUPERCLASSES: dict[str, list[str]] = {
    "aquatic_mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food_containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit_and_vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household_electrical_devices": ["clock", "keyboard", "lamp", "telephone", "television"],
    "household_furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large_carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large_man-made_outdoor_things": ["bridge", "castle", "house", "road", "skyscraper"],
    "large_natural_outdoor_scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "large_omnivores_and_herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium_mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non-insect_invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small_mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles_1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles_2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}

CLASSES: list[str] = sorted(c for cs in SUPERCLASSES.values() for c in cs)  # torchvision order
SUPERCLASS_OF: dict[str, str] = {c: s for s, cs in SUPERCLASSES.items() for c in cs}

# level: "exact" (same concept exists), "partial" (related or name clash), "none".
HAND_OVERLAP: dict[str, tuple[str, list[str]]] = {
    "apple": ("partial", ["Granny Smith"]), "aquarium_fish": ("partial", ["goldfish"]),
    "baby": ("none", []), "bear": ("exact", ["brown bear", "American black bear", "ice bear"]),
    "beaver": ("exact", ["beaver"]), "bed": ("partial", ["four-poster"]), "bee": ("exact", ["bee"]),
    "beetle": ("exact", ["ladybug", "leaf beetle", "dung beetle"]),
    "bicycle": ("exact", ["mountain bike", "bicycle-built-for-two"]),
    "bottle": ("exact", ["beer bottle", "wine bottle", "water bottle", "pop bottle"]),
    "bowl": ("exact", ["mixing bowl", "soup bowl"]), "boy": ("none", []),
    "bridge": ("exact", ["suspension bridge", "steel arch bridge"]),
    "bus": ("exact", ["school bus", "trolleybus", "minibus"]),
    "butterfly": ("exact", ["monarch", "admiral", "ringlet"]), "camel": ("exact", ["Arabian camel"]),
    "can": ("partial", ["milk can", "ashcan"]), "castle": ("exact", ["castle"]),
    "caterpillar": ("none", []), "cattle": ("exact", ["ox"]),
    "chair": ("exact", ["barber chair", "folding chair", "rocking chair"]),
    "chimpanzee": ("exact", ["chimpanzee"]), "clock": ("exact", ["analog clock", "wall clock"]),
    "cloud": ("none", []), "cockroach": ("exact", ["cockroach"]), "couch": ("exact", ["studio couch"]),
    "crab": ("exact", ["Dungeness crab", "rock crab", "fiddler crab"]),
    "crocodile": ("exact", ["African crocodile", "American alligator"]),
    "cup": ("exact", ["cup", "coffee mug"]), "dinosaur": ("partial", ["triceratops"]),
    "dolphin": ("partial", ["killer whale"]),
    "elephant": ("exact", ["African elephant", "Indian elephant", "tusker"]),
    "flatfish": ("none", []), "forest": ("none", []),
    "fox": ("exact", ["red fox", "kit fox", "Arctic fox", "grey fox"]), "girl": ("none", []),
    "hamster": ("exact", ["hamster"]), "house": ("partial", ["boathouse"]),
    "kangaroo": ("partial", ["wallaby"]), "keyboard": ("exact", ["computer keyboard"]),
    "lamp": ("exact", ["table lamp"]), "lawn_mower": ("exact", ["lawn mower"]),
    "leopard": ("exact", ["leopard", "snow leopard"]), "lion": ("exact", ["lion"]),
    "lizard": ("exact", ["green lizard", "common iguana"]),
    "lobster": ("exact", ["American lobster", "spiny lobster"]), "man": ("none", []),
    "maple_tree": ("none", []), "motorcycle": ("partial", ["moped", "motor scooter"]),
    "mountain": ("partial", ["alp", "volcano"]), "mouse": ("partial", ["mouse"]),  # computer mouse
    "mushroom": ("exact", ["mushroom", "agaric"]), "oak_tree": ("none", []),
    "orange": ("exact", ["orange"]), "orchid": ("partial", ["yellow lady's slipper"]),
    "otter": ("exact", ["otter"]), "palm_tree": ("none", []), "pear": ("none", []),
    "pickup_truck": ("exact", ["pickup"]), "pine_tree": ("none", []), "plain": ("none", []),
    "plate": ("exact", ["plate"]), "poppy": ("none", []), "porcupine": ("exact", ["porcupine"]),
    "possum": ("none", []), "rabbit": ("exact", ["wood rabbit", "hare", "Angora"]),
    "raccoon": ("none", []), "ray": ("exact", ["stingray", "electric ray"]), "road": ("none", []),
    "rocket": ("partial", ["missile", "projectile"]), "rose": ("none", []),
    "sea": ("partial", ["seashore"]), "seal": ("partial", ["sea lion"]),
    "shark": ("exact", ["great white shark", "tiger shark", "hammerhead"]), "shrew": ("none", []),
    "skunk": ("exact", ["skunk"]), "skyscraper": ("none", []), "snail": ("exact", ["snail"]),
    "snake": ("exact", ["king snake", "garter snake", "green mamba"]),
    "spider": ("exact", ["black widow", "tarantula", "garden spider"]),
    "squirrel": ("exact", ["fox squirrel"]), "streetcar": ("exact", ["streetcar"]),
    "sunflower": ("none", []), "sweet_pepper": ("exact", ["bell pepper"]),
    "table": ("exact", ["dining table"]), "tank": ("exact", ["tank"]),
    "telephone": ("exact", ["dial telephone", "cellular telephone", "pay-phone"]),
    "television": ("exact", ["television"]), "tiger": ("exact", ["tiger"]),
    "tractor": ("exact", ["tractor"]),
    "train": ("exact", ["passenger car", "electric locomotive", "steam locomotive", "bullet train"]),
    "trout": ("none", []), "tulip": ("none", []),
    "turtle": ("exact", ["loggerhead", "leatherback turtle", "box turtle", "mud turtle", "terrapin"]),
    "wardrobe": ("exact", ["wardrobe"]), "whale": ("exact", ["grey whale", "killer whale"]),
    "willow_tree": ("none", []), "wolf": ("exact", ["timber wolf", "white wolf", "red wolf"]),
    "woman": ("none", []), "worm": ("partial", ["nematode"]),
}

assert len(CLASSES) == 100 and set(HAND_OVERLAP) == set(CLASSES)
