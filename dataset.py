from PIL import Image
import os
from torch.utils.data import Dataset
import numpy as np

class LowHighDataset(Dataset):
    def __init__(self, root_low, root_high, transform=None):
        self.root_low = root_low
        self.root_high = root_high
        self.transform = transform

        self.low_images = os.listdir(root_low)
        self.high_images = os.listdir(root_high)
        self.length_dataset = max(len(self.low_images), len(self.high_images)) # 1000, 1500
        self.low_len = len(self.low_images)
        self.high_len = len(self.high_images)

    def __len__(self):
        return self.length_dataset

    def __getitem__(self, index):
        low_img = self.low_images[index % self.low_len]
        high_img = self.high_images[index % self.high_len]

        low_path = os.path.join(self.root_low, low_img)
        high_path = os.path.join(self.root_high, high_img)

        low_img = np.array(Image.open(low_path).convert("RGB"))
        high_img = np.array(Image.open(high_path).convert("RGB"))

        if self.transform:
            augmentations = self.transform(image=low_img, image0=high_img)
            low_img = augmentations["image"]
            high_img = augmentations["image0"]

        return low_img, high_img





