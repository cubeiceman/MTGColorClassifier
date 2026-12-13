import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torch
import os

class MTGDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, transform=None):
        self.df: pd.DataFrame = df
        self.img_dir: str = img_dir
        self.transform = transform
        self.COLOR_MAP: dict[str, int] = {"W": 0, "U": 1, "B": 2, "R": 3, "G": 4, "C": 5}
        self.color_dir: dict[str, str] = {"W": "white/", "U": "blue/", "B": "black/", "R": "red/", "G": "green/", "C": "colorless/"}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row: pd.Series = self.df.iloc[idx]
        color: str = row["colors_str"]
        img_path: str = os.path.join(self.img_dir, self.color_dir[color], f"{row["id"]}.png")
        
        with Image.open(img_path) as pil_image:
            image = pil_image.convert("RGB")
        
        label = torch.tensor(self.COLOR_MAP[color], dtype=torch.long)

        if self.transform:
            image = self.transform(image)

        return image, label, row["id"]

    def __getfeature__(self, idx, feature):
        return self.df.iloc[idx][feature]