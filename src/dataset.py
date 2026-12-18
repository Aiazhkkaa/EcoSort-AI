from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from torch.utils.data import Dataset
from torchvision.transforms import (ColorJitter, Compose, InterpolationMode, Normalize,
                                    RandomHorizontalFlip, RandomRotation, Resize, ToTensor)

from src.common import KEYS, ROOT, read_csv

register_heif_opener()

PREPROCESS = Compose([
    Resize((224, 224), antialias=True),
    ToTensor(),
    Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
TRAIN_AUGMENTATION = Compose([
    RandomHorizontalFlip(),
    RandomRotation(8, interpolation=InterpolationMode.BILINEAR, fill=(124, 116, 104)),
    ColorJitter(brightness=0.15, contrast=0.15),
    PREPROCESS,
])


def rgb_image(image):
    return ImageOps.exif_transpose(image).convert("RGB")


class WasteDataset(Dataset):
    def __init__(self, split, augment=False):
        if augment and split != "train":
            raise ValueError("Augmentation is only allowed for training images.")
        self.transform = TRAIN_AUGMENTATION if augment else PREPROCESS
        if split == "test":
            self.rows = read_csv(ROOT / "data/test_manifest.csv")
            self.labels = [KEYS.index(row["true_label"]) for row in self.rows]
        elif split in {"train", "val"}:
            self.rows = [row for row in read_csv(ROOT / "data/split_manifest.csv")
                         if row["split"] == split]
            self.labels = [int(row["class_id"]) for row in self.rows]
            if any(KEYS[label] != row["class_key"] for label, row in zip(self.labels, self.rows)):
                raise ValueError("Manifest class mapping is inconsistent.")
        else:
            raise ValueError(f"Unknown split: {split}")
        if not self.rows:
            raise ValueError(f"Empty split: {split}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(ROOT / self.rows[index]["relative_path"]) as image:
            return self.transform(rgb_image(image)), self.labels[index]
