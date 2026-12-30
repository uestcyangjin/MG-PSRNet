"""NWPU-RESISC45 dataset loader with deterministic stratified train/val/test splits.

Expected directory layout (after extracting NWPU-RESISC45.zip):

Dataset/NWPU_RESISC45/
└── NWPU-RESISC45/
    ├── airplane/
    ├── airport/
    ├── ...
    └── wetland/

NWPU-RESISC45 contains 45 remote-sensing scene classes with 700 RGB JPEG
images per class. This loader creates reproducible class-wise splits because
this project uses a custom 70/10/20 train/val/test protocol.

Every returned PIL image is explicitly converted to RGB. Resizing from the
original 256x256 to 224x224 is intentionally handled by data_factory.py.
"""

from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "Dataset" / "NWPU_RESISC45"
BASE_FOLDER = "NWPU-RESISC45"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXPECTED_IMAGES_PER_CLASS = 700

# Canonical NWPU-RESISC45 class order.
CLASSES = (
    "airplane",
    "airport",
    "baseball_diamond",
    "basketball_court",
    "beach",
    "bridge",
    "chaparral",
    "church",
    "circular_farmland",
    "cloud",
    "commercial_area",
    "dense_residential",
    "desert",
    "forest",
    "freeway",
    "golf_course",
    "ground_track_field",
    "harbor",
    "industrial_area",
    "intersection",
    "island",
    "lake",
    "meadow",
    "medium_residential",
    "mobile_home_park",
    "mountain",
    "overpass",
    "palace",
    "parking_lot",
    "railway",
    "railway_station",
    "rectangular_farmland",
    "river",
    "roundabout",
    "runway",
    "sea_ice",
    "ship",
    "snowberg",
    "sparse_residential",
    "stadium",
    "storage_tank",
    "tennis_court",
    "terrace",
    "thermal_power_station",
    "wetland",
)


class NWPUResisc45Dataset(Dataset):
    """NWPU-RESISC45 scene-classification dataset.

    Args:
        root: Directory containing ``NWPU-RESISC45`` or the
            ``NWPU-RESISC45`` directory itself.
        split: ``train``, ``val`` or ``test``.
        transform: torchvision/PIL transform applied to each RGB image.
        train_ratio: Per-class training fraction.
        val_ratio: Per-class validation fraction.
        seed: Random seed controlling the deterministic per-class split.
        verify_counts: If True, require exactly 700 images in every class.

    Returns:
        ``(image, label)`` where image is an RGB PIL image or transformed
        tensor and label is an integer in [0, 44].
   With the default 70/10/20 split, each class contributes:
        train: 490 images
        val:    70 images
        test:  140 images
    """


    num_classes = 45
    classes = CLASSES


    def __init__(
            self,
            root=DEFAULT_ROOT,
            split="train",
            transform=None,
            train_ratio=0.70,
            val_ratio=0.10,
            seed=42,
            verify_counts=True,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("NWPU-RESISC45 split must be 'train', 'val' or 'test'.")
        if not (0.0 < train_ratio < 1.0):
            raise ValueError("train_ratio must be in (0, 1).")
        if not (0.0 <= val_ratio < 1.0):
            raise ValueError("val_ratio must be in [0, 1).")
        if train_ratio + val_ratio >= 1.0:
            raise ValueError("train_ratio + val_ratio must be < 1.")

        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.transform = transform
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.test_ratio = 1.0 - self.train_ratio - self.val_ratio
        self.seed = int(seed)
        self.verify_counts = bool(verify_counts)

        # Accept either:
        #   root=/.../NWPU_RESISC45
        # or
        #   root=/.../NWPU_RESISC45/NWPU-RESISC45
        if self.root.name == BASE_FOLDER:
            self.image_root = self.root
        else:
            self.image_root = self.root / BASE_FOLDER

        if not self.image_root.is_dir():
            raise FileNotFoundError(
                f"NWPU-RESISC45 directory not found: {self.image_root}\n"
                "Extract NWPU-RESISC45.zip so that this directory exists."
            )

        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.samples = []
        self.targets = []

        # Require the canonical 45 class directories. Using the explicit class
        # order keeps label IDs stable across machines and filesystem orderings.
        missing_classes = [
            class_name
            for class_name in self.classes
            if not (self.image_root / class_name).is_dir()
        ]
        if missing_classes:
            raise ValueError(
                f"Missing {len(missing_classes)} NWPU-RESISC45 class directories in "
                f"{self.image_root}: {missing_classes[:8]}"
                + (" ..." if len(missing_classes) > 8 else "")
            )

        for class_index, class_name in enumerate(self.classes):
            class_dir = self.image_root / class_name
            image_paths = sorted(
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )

            if not image_paths:
                raise ValueError(f"No images found in NWPU-RESISC45 class: {class_dir}")

            if self.verify_counts and len(image_paths) != EXPECTED_IMAGES_PER_CLASS:
                raise ValueError(
                    f"Expected {EXPECTED_IMAGES_PER_CLASS} images in class "
                    f"'{class_name}', but found {len(image_paths)} in {class_dir}."
                )

            # Deterministic stratification: every class is independently
            # shuffled using a class-specific RNG derived from the global seed.
            rng = random.Random(self.seed + class_index)
            rng.shuffle(image_paths)

            n = len(image_paths)
            n_train = int(n * self.train_ratio)
            n_val = int(n * self.val_ratio)

            if n_train == 0 or n_val == 0 or n - n_train - n_val == 0:
                raise ValueError(
                    f"Class '{class_name}' has only {n} images; cannot create "
                    "non-empty train/val/test subsets with the requested ratios."
                )

            if split == "train":
                selected = image_paths[:n_train]
            elif split == "val":
                selected = image_paths[n_train:n_train + n_val]
            elif split == "test":
                selected = image_paths[n_train + n_val:]

            self.samples.extend((path, class_index) for path in selected)
            self.targets.extend([class_index] * len(selected))

        # Keep aliases consistent with the other Dataset classes in this project.
        self.labels = self.targets


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, index):
        path, target = self.samples[index]

        # The original dataset is RGB, but explicitly converting makes the
        # 3-channel model input invariant to unusual/corrupted image modes.
        with Image.open(path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, int(target)
