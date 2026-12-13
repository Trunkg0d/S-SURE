import torch
from torchvision import datasets
from torchvision import transforms
from torch.utils.data import DataLoader
import os
from io import open
import pickle
torch.multiprocessing.set_sharing_strategy("file_system")

ds_root = os.environ.get("SSURE_DATA_ROOT", os.path.join(os.path.dirname(__file__), "data"))

def read_pickle(pkl_file):
    with open(pkl_file, "rb") as handle:
        data = pickle.load(handle)
    return data

def write_pickle(data, pkl_file):
    with open(pkl_file, "wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


nclasses_dict = {
    "cifar10": 10,
    "cifar100": 100,
    "stl10": 10,
}

xshape_dict = {
    "cifar10": [3, 32, 32],
    "cifar100": [3, 32, 32],
    "stl10": [3, 96, 96],
}

ds_dict = {
    "cifar10": datasets.CIFAR10,
    "cifar100": datasets.CIFAR100,
    "stl10": datasets.STL10,
}

ds_dir_dict = {
    "cifar10": "cifar10",
    "cifar100": "cifar100",
    "stl10": "stl10",
}

ds_type_dict = {
    "cifar10": "image",
    "cifar100": "image",
    "stl10": "image",
}

task_type_dict = {
    "cifar10": "classification",
    "cifar100": "classification",
    "stl10": "classification",
}

transforms_noaugment = {
    "cifar10": [],
    "cifar100": [],
    "stl10": [],
}

transforms_augment = {
    "cifar10": [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ],
    "cifar100": [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ],
    "stl10": [
        transforms.RandomCrop(96, padding=4),
        transforms.RandomHorizontalFlip(),
    ],
}

ds_mean = {
    "cifar10": [0.4914, 0.4822, 0.4465],
    "cifar100": [0.5071, 0.4867, 0.4408],
    "stl10": [0.4467, 0.4398, 0.4066],
}

ds_std = {
    "cifar10": [0.2023, 0.1994, 0.2010],
    "cifar100": [0.2675, 0.2565, 0.2761],
    "stl10": [0.2603, 0.2566, 0.2713],
}


def get_dataloaders(
    ds: str = "cifar10",
    batch_size: int = 256,
    augment: bool = True,
    shuffle_train=True,
    shuffle_test=False,
    num_workers=0,
):
    """returns train and test loaders"""

    transform_train_list, transform_test_list = [transforms.ToTensor()], [
        transforms.ToTensor()
    ]

    if augment:
        transform_train_list += transforms_augment[ds]
    else:
        transform_train_list += transforms_noaugment[ds]

    transform_test_list += transforms_noaugment[ds]

    transform_train_list += [transforms.Normalize(mean=ds_mean[ds], std=ds_std[ds])]
    transform_test_list += [transforms.Normalize(mean=ds_mean[ds], std=ds_std[ds])]

    transform_train = transforms.Compose(transform_train_list)
    transform_test = transforms.Compose(transform_test_list)

    if ds == "stl10":
        dataset_train = ds_dict[ds](
            root=f"{ds_root}/{ds_dir_dict[ds]}",
            split='train',
            transform=transform_train,
            download=True,
        )
        dataset_test = ds_dict[ds](
            root=f"{ds_root}/{ds_dir_dict[ds]}",
            split='test',
            transform=transform_test,
            download=True,
        )
    else:
        dataset_train = ds_dict[ds](
            root=f"{ds_root}/{ds_dir_dict[ds]}",
            train=True,
            transform=transform_train,
            download=True,
        )
        dataset_test = ds_dict[ds](
            root=f"{ds_root}/{ds_dir_dict[ds]}",
            train=False,
            transform=transform_test,
            download=False,
        )

    dl_train = DataLoader(
        dataset=dataset_train,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
    )
    dl_test = DataLoader(
        dataset=dataset_test,
        batch_size=batch_size,
        shuffle=shuffle_test,
        num_workers=num_workers,
        pin_memory=True,
    )

    return dl_train, dl_test