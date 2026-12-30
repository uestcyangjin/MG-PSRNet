import torchvision
from torchvision import transforms, datasets
import os
from DataLoader.covid_data import ImageFolderDataset, build_covid_transform
from DataLoader.bloodmnist_data import BloodMNIST224Dataset, DEFAULT_ROOT as BLOODMNIST_ROOT
from DataLoader.organcmnist_data import OrganCMNIST224Dataset, DEFAULT_ROOT as ORGANCMNIST_ROOT
from DataLoader.nwpu_resisc45_data import NWPUResisc45Dataset, DEFAULT_ROOT as NWPU_RESISC45_ROOT


def data_factory(dataset_name: str, data_type: str, args):

    if dataset_name == "covid":
        if getattr(args, "num_classes", 2) != 2:
            raise ValueError("COVID has 2 classes; set --num_classes 2.")
        data_root = os.path.abspath(
            os.path.join(os.getcwd(), "../", "Dataset", "COVID_CT"))  # get data root path
        transform = build_covid_transform(rotate=getattr(args, f"gtrans_for_{data_type}", False))
        dataset = ImageFolderDataset(root=data_root, split=data_type, transform=transform)
        print(f"using {len(dataset)} COVID images for {data_type}.")
        return dataset

    elif dataset_name.lower() in ("bloodmnist", "bloodmnist224", "bloodmnist_224"):
        if data_type not in ("train", "val", "test"):
            raise ValueError(f"Unknown BloodMNIST datatype: {data_type}")
        if getattr(args, "num_classes", 8) != 8:
            raise ValueError("BloodMNIST+224 has 8 classes; set --num_classes 8.")

        transform_steps = []
        rotate_data = getattr(args, f"gtrans_for_{data_type}", False)
        if rotate_data:
            transform_steps.append(transforms.RandomRotation(
                (0, 360), interpolation=transforms.InterpolationMode.BILINEAR, fill=0
            ))
        # Match this project's CT normalization; these are not estimated blood-cell statistics.
        transform_steps.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
        ])
        # eval_angle = getattr(args, "bloodmnist_eval_angle", None) if data_type != "train" else None
        # eval_seed = (
        #     getattr(args, "bloodmnist_eval_seed", 0)
        #     if data_type != "train" and rotate_data else None
        # )
        dataset = BloodMNIST224Dataset(
            root=getattr(args, "bloodmnist_root", None) or BLOODMNIST_ROOT,
            split=data_type,
            transform=transforms.Compose(transform_steps),
            download=getattr(args, "bloodmnist_download", False),
            # rotation_seed=eval_seed,
            # rotation_angle=eval_angle,
        )
        print(f"using {len(dataset)} BloodMNIST+224 images for {data_type} (official split).")
        return dataset

    elif dataset_name.lower() in ("organcmnist"):
        organ_key = dataset_name.lower().removesuffix("_224").removesuffix("224")
        dataset_class, default_root = {
        "organcmnist": (OrganCMNIST224Dataset, ORGANCMNIST_ROOT),
        }[organ_key]
        display_name = dataset_class.dataset_name
        if data_type not in ("train", "val", "test"):
            raise ValueError(f"Unknown {display_name} datatype: {data_type}")
        if getattr(args, "num_classes", 11) != 11:
            raise ValueError(f"{display_name}+224 has 11 classes; set --num_classes 11.")

        transform_steps = []
        rotate_data = getattr(args, f"gtrans_for_{data_type}", False)
        if rotate_data:
            transform_steps.append(transforms.RandomRotation(
                (0, 360), interpolation=transforms.InterpolationMode.BILINEAR, fill=0
            ))
        # Match the existing OrganAMNIST augmentation and CT normalization.
        transform_steps.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
        ])
        dataset = dataset_class(
            root=getattr(args, f"{organ_key}_root", None) or default_root,
            split=data_type,
            transform=transforms.Compose(transform_steps),
            download=getattr(args, f"{organ_key}_download", False),
        )
        print(f"using {len(dataset)} {display_name}+224 images for {data_type} (official split).")
        return dataset

    elif dataset_name.lower() in ("nwpu", "nwpu_resisc", "nwpu_resisc45"):
        if data_type not in ("train", "val", "test"):
            raise ValueError(f"Unknown NWPUResisc45 datatype: {data_type}")
        if getattr(args, "num_classes", 45) != 45:
            raise ValueError("NWPUResisc45 has 45 object classes; set --num_classes 45.")

        transform_steps = []
        # Force every input to exactly 224 x 224 before ToTensor().
        transform_steps.append(transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR), )

        rotate_data = getattr(args, f"gtrans_for_{data_type}", False)

        if rotate_data:
            transform_steps.append(
                transforms.RandomRotation(
                    (0, 360),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    fill=0,
                )
            )

        transform_steps.extend([
            transforms.ToTensor(),
            # Caltech-256 contains natural RGB images. ImageNet normalization is
            # appropriate for standard 224x224 natural-image classifiers and
            # pretrained ImageNet baselines.
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

        dataset = NWPUResisc45Dataset(
            root=getattr(args, "nwpu_resisc45_root", None) or NWPU_RESISC45_ROOT,
            split=data_type,
            transform=transforms.Compose(transform_steps),
            train_ratio=getattr(args, "nwpu_resisc45_train_ratio", 0.70),
            val_ratio=getattr(args, "nwpu_resisc45_val_ratio", 0.10),
            seed=getattr(args, "seed", 42),
            verify_counts=getattr(args, "nwpu_resisc45_verify_counts", True),
        )

        print(
            f"using {len(dataset)} NWPU-RESISC45 images for {data_type} "
            f"(stratified 70/10/20 split, 224x224 RGB)."
        )
        return dataset

    else:
        raise ValueError(f"Unknown Dataset: {dataset_name}")



