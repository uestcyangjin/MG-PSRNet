import os
import random
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import KFold
from torchvision import transforms

IMG_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')


def build_covid_transform(rotate=False, channels=3):
    """Shared COVID preprocessing; rotation is controlled by each split's flag."""
    if channels not in (1, 3):
        raise ValueError("channels must be 1 or 3")
    steps = [
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
    ]
    if rotate:
        steps.append(transforms.RandomRotation(
            (0, 360), interpolation=transforms.InterpolationMode.BILINEAR, fill=0
        ))
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,) * channels, std=(0.25,) * channels),
    ])
    return transforms.Compose(steps)


def is_image_file(filename):
    return filename.lower().endswith(IMG_EXTENSIONS)


class ImageFolderDataset(Dataset):

    def __init__(self,
                 root,
                 split="train",            # train / val / test
                 val_ratio=0.1,
                 test_ratio=0.2,
                 transform=None,
                 shuffle=True,
                 seed=42,

                 # K-fold
                 k_fold=None,             # 设置为整数启用 K-Fold
                 fold_index=None          # 当前 fold 编号
                 ):
        """
        一个类同时支持普通划分 & k-fold 交叉验证
        """

        self.root = root
        self.split = split
        self.transform = transform
        self.seed = seed

        # 自动收集样本
        self.samples, self.class_to_idx = self._scan_dataset()

        # K-fold 或 train/val/test 二选一
        if k_fold is not None:
            assert fold_index is not None, "使用 K-Fold 时必须传 fold_index"
            self.samples = self._apply_kfold(self.samples, k_fold, fold_index, split)
        else:
            self.samples = self._apply_normal_split(self.samples, val_ratio, test_ratio, shuffle)

        print(f"[{split}] 样本数: {len(self.samples)}")

    # ===========================================================
    # 扫描数据集
    # ===========================================================
    def _scan_dataset(self):
        classes = sorted(os.listdir(self.root))
        class_to_idx = {cls: i for i, cls in enumerate(classes)}

        samples = []
        for cls in classes:
            folder = os.path.join(self.root, cls)
            for fname in os.listdir(folder):
                if is_image_file(fname):
                    samples.append((os.path.join(folder, fname), class_to_idx[cls]))

        return samples, class_to_idx

    # ===========================================================
    # 普通 train/val/test 划分
    # ===========================================================
    def _apply_normal_split(self, samples, val_ratio, test_ratio, shuffle):

        random.seed(self.seed)

        if shuffle:
            random.shuffle(samples)

        total = len(samples)
        val_size = int(total * val_ratio)
        test_size = int(total * test_ratio)
        train_size = total - val_size - test_size

        train_samples = samples[:train_size]
        val_samples = samples[train_size:train_size + val_size]
        test_samples = samples[train_size + val_size:]

        if self.split == "train":
            return train_samples
        elif self.split == "val":
            return val_samples
        elif self.split == "test":
            return test_samples
        else:
            raise ValueError("split must be train/val/test")

    # ===========================================================
    # K-fold 划分
    # ===========================================================
    def _apply_kfold(self, samples, k, fold_index, split):
        """
        K-fold 划分方式：
        - train：除了 fold_index 的所有 fold
        - val：当前 fold_index 的 fold
        - test：和 val 一样，也可以单独设置
        """

        kf = KFold(n_splits=k, shuffle=True, random_state=self.seed)
        folds = list(kf.split(samples))

        train_idx, val_idx = folds[fold_index]

        train_samples = [samples[i] for i in train_idx]
        val_samples = [samples[i] for i in val_idx]

        if split == "train":
            return train_samples
        elif split == "val" or split == "test":
            return val_samples
        else:
            raise ValueError("split must be train / val (或 test 使用 val fold)")

    # ===========================================================
    # Dataset 接口
    # ===========================================================
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label
