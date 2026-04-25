# this script is to get mean and std for img dataset

import torch
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
from tqdm import tqdm


class ImageDataset(Dataset): # AI generated
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform

        self.image_files = [img for img in os.listdir(img_dir)]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image

def get_mean_std(dataloader):
    channels_sum, channels_squared_sum, num_batches = 0, 0, 0
    
    for data in tqdm(dataloader, desc="running", unit="batch"):
        channels_sum += torch.mean(data, dim=[0, 2, 3])
        channels_squared_sum += torch.mean(data**2, dim=[0, 2, 3])
        num_batches += 1
    
    mean = channels_sum / num_batches
    std = (channels_squared_sum / num_batches - mean**2)**0.5
    
    return mean, std

if __name__ == '__main__':
    data_path = 'data/archive/images'
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = ImageDataset(img_dir=data_path, transform=transform)
    loader = DataLoader(dataset, batch_size=64, num_workers=4)

    mean, std = get_mean_std(loader)
    
    print(f"mean: {mean}")
    print(f"std: {std}")