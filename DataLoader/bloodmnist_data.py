"""BloodMNIST+224 with official splits and memory-mapped image storage.

Data/label metadata: https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py
Reads the official NPZ directly; the medmnist package is not required.
"""

import math
import operator
import os
from pathlib import Path
import random
import shutil
import tempfile
import zipfile

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.utils import download_url
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import rotate


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "Dataset" / "BloodMNIST"
FILENAME = "bloodmnist_224.npz"
DOWNLOAD_URL = "https://zenodo.org/records/10519652/files/bloodmnist_224.npz?download=1"
MD5 = "b718ff6835fcbdb22ba9eacccd7b2601"
OFFICIAL_SPLIT_SIZES = {"train": 11959, "val": 1712, "test": 3421}


class BloodMNIST224Dataset(Dataset):
    """Return (RGB PIL image or transformed tensor, integer class in [0, 7]).

    Only the requested official split is read, with no random repartitioning.
    Image NPY members are streamed to a disk cache once and opened read-only.
    Spawned DataLoader workers reopen that cache instead of copying all images.
    rotation_seed fixes one angle per split/index; rotation_angle overrides it.
    """

    num_classes = 8
    classes = (
        "basophil", "eosinophil", "erythroblast",
        "immature granulocytes(myelocytes, metamyelocytes and promyelocytes)",
        "lymphocyte", "monocyte", "neutrophil", "platelet",
    )

    def __init__(self, root=DEFAULT_ROOT, split="train", transform=None,
                 download=False, rotation_seed=None, rotation_angle=None):
        if split not in OFFICIAL_SPLIT_SIZES:
            raise ValueError("BloodMNIST split must be 'train', 'val' or 'test'.")
        if rotation_angle is not None and not math.isfinite(rotation_angle):
            raise ValueError("rotation_angle must be finite.")

        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.transform = transform
        self.rotation_seed = rotation_seed
        self.rotation_angle = rotation_angle
        self.class_to_idx = dict(zip(self.classes, range(self.num_classes)))
        self._images = None
        archive_path = self.root / FILENAME

        if not archive_path.is_file():
            if not download:
                raise FileNotFoundError(
                    f"BloodMNIST+224 not found: {archive_path}\n"
                    "Place bloodmnist_224.npz in --bloodmnist_root, or set "
                    f"--bloodmnist_download true. Official URL: {DOWNLOAD_URL}"
                )
            self.root.mkdir(parents=True, exist_ok=True)
            download_url(DOWNLOAD_URL, str(self.root), filename=FILENAME, md5=MD5)

        with zipfile.ZipFile(archive_path) as archive:
            image_key, label_key = f"{split}_images.npy", f"{split}_labels.npy"
            if image_key not in archive.namelist() or label_key not in archive.namelist():
                raise ValueError(f"{archive_path} is missing the official {split} arrays.")
            with archive.open(label_key) as label_file:
                labels = np.load(label_file, allow_pickle=False)
            if labels.ndim == 2 and labels.shape[1] == 1:
                labels = labels[:, 0]
            if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError("BloodMNIST labels must be integer arrays of shape (N, 1) or (N,).")
            if labels.size == 0 or np.any((labels < 0) | (labels >= self.num_classes)):
                raise ValueError("BloodMNIST labels must be nonempty and in [0, 7].")
            self.targets = labels.astype(np.int64, copy=False)
            self.labels = self.targets
            self._image_path = self._cache_images(archive, image_key)

        # Inspect headers without materializing the full split in RAM.
        images = self.images
        if images.shape != (len(self.targets), 224, 224, 3) or images.dtype != np.uint8:
            shape, dtype = images.shape, images.dtype
            self.close()
            raise ValueError(
                f"Expected BloodMNIST+224 uint8 RGB (N, 224, 224, 3), got {shape} {dtype}. "
                "Use bloodmnist_224.npz, not the 28/64/128 version."
            )
        self.close()

    def _cache_images(self, archive, member):
        info = archive.getinfo(member)
        cache_dir = self.root / ".bloodmnist_224_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        # ZIP metadata keys the cache to the image content, not just its filename.
        cache_path = cache_dir / f"{self.split}_images_{info.CRC:08x}_{info.file_size}.npy"
        if cache_path.is_file() and cache_path.stat().st_size == info.file_size:
            return cache_path

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as target:
                temporary_path = Path(target.name)
                with archive.open(member) as source:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            # Other workers never observe an incompletely extracted NPY.
            os.replace(temporary_path, cache_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return cache_path

    @property
    def images(self):
        if self._images is None:
            self._images = np.load(self._image_path, mmap_mode="r", allow_pickle=False)
        return self._images

    def close(self):
        """Release this process's mapping; a later access reopens it."""
        if self._images is not None:
            self._images._mmap.close()
            self._images = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_images"] = None
        return state

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        image = Image.fromarray(self.images[index]).convert("RGB")
        # angle = self.rotation_angle
        # if angle is None and self.rotation_seed is not None:
        #     # Local RNG leaves training/global RNG state untouched.
        #     angle = random.Random(f"{self.rotation_seed}:{self.split}:{index}").uniform(0, 360)
        # if angle is not None:
        #     image = rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.targets[index])
