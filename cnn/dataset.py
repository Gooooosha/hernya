import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class StegoDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ])

        clean_dir = os.path.join(root_dir, "train", "train", "clean")
        stego_dir = os.path.join(root_dir, "train", "train", "stego")

        for fname in os.listdir(clean_dir):
            self.samples.append((os.path.join(clean_dir, fname), 0))

        for fname in os.listdir(stego_dir):
            self.samples.append((os.path.join(stego_dir, fname), 1))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path)
        image = self.transform(image)
        return image, label
