import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(img_size: int, train: bool): #builds a list of steps applied to each image in our dataset
    steps = [transforms.Resize((img_size, img_size))] #resize to img_size (64 for the CNN, from utils.py)
    if train:
        steps += [
            transforms.RandomHorizontalFlip(), #50% chance to mirror left-right
            transforms.RandomVerticalFlip(), #50% chance to flip upside-down
            transforms.RandomRotation(20), #rotate by a random angle between −20° and +20°
        ] #That's a fix for high variance (overfitting), make it memeorize each exact pixel
    steps += [
        transforms.ToTensor(),                              # [3, H, W] first
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),  # (value - mean) / std per channel. Centers the data around 0, this helps with training. 
    ]
    return transforms.Compose(steps) #bundles the list into one function you can call on an image


class PlantCSV(Dataset): #Dataset class
    def __init__(self, csv_path, data_dir, transform):
        self.data_dir = Path(data_dir)
        self.transform = transform
        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))   # custom PyTorch dataset: {"path": "Tomato___healthy/abc.JPG", "label": "Tomato___healthy", "label_idx": "37", ...}

    def __len__(self): #PyTorch asks how many images?. the answer is the number of rows (32,436 for train)
        return len(self.rows)

    def __getitem__(self, i): #Pytorhc asks for the the image #i. 
        row = self.rows[i] #get row i
        img = Image.open(self.data_dir / row["path"]).convert("RGB") #open the image file and convert it to RGB (3 channels)
        return self.transform(img), int(row["label_idx"]) #return the transformed image and the label index (0-37 for 38 classes)


def make_loader(split, data_dir, img_size, splits_dir="splits", batch_size=64,num_workers=4): #split is train, val or test.
    is_train = split == "train" # controls both transforms and shuffling
    ds = PlantCSV(Path(splits_dir) / f"{split}.csv", data_dir, #same as lab. batch size 64, shuffling for training so model learns nothing from order, and 4 backround processing workers to load images faster.
                  build_transforms(img_size, is_train))
    return DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                      num_workers=num_workers)
