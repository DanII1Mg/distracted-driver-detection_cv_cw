'''	DriverDataset по индексу берёт одну строку CSV, открывает фото и возвращает пару изображение и числовая метка.'''
from PIL import Image
from torch.utils.data import Dataset

class DriverDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")

        label = int(row["label"])

        if self.transform is not None:
            image = self.transform(image)

        return image, label
