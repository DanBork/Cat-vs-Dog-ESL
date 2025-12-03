import os
import random
from pathlib import Path

from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models


NEW_DATA_DIR = "new_data"   # tu jest new_data/cat i new_data/dog
BATCH_SIZE = 32
RANDOM_SEED = 42
MODEL_PATH = "resnet18_dogs_cats_fp32.pth"   # zapisany wcześniej model


# ===== Dataset na nowy zbiór =====

class DogsCatsDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples  # lista (Path, label)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label


def get_new_dataloader():
    root = Path(NEW_DATA_DIR)
    cat_dir = root / "cat"
    dog_dir = root / "dog"

    if not cat_dir.exists() or not dog_dir.exists():
        raise RuntimeError(f"Brak folderów {cat_dir} i/lub {dog_dir}")

    samples = []

    def add_images_from_dir(directory: Path, label: int):
        exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
        for ext in exts:
            for path in directory.glob(ext):
                samples.append((path, label))

    # cat = 0, dog = 1 (tak samo jak w treningu!)
    add_images_from_dir(cat_dir, 0)
    add_images_from_dir(dog_dir, 1)

    if len(samples) == 0:
        raise RuntimeError("Brak obrazów w new_data/cat i new_data/dog")

    random.seed(RANDOM_SEED)
    random.shuffle(samples)

    print(f"Liczba obrazów w nowym zbiorze: {len(samples)}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    dataset = DogsCatsDataset(samples, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)
    return loader


# ===== Model taki sam jak w main.py =====

def create_model_resnet18(num_classes=2):
    model = models.resnet18(weights=None)  # tu bez pretrain, bo zaraz wczytamy wagi
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    loss = running_loss / total
    acc = correct / total
    return loss, acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Używane urządzenie:", device)

    # 1. Loader na nowy dataset
    new_loader = get_new_dataloader()

    # 2. Odtworzenie modelu i wczytanie wag
    model = create_model_resnet18(num_classes=2)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)

    criterion = nn.CrossEntropyLoss()

    # 3. Ewaluacja na nowym zbiorze
    loss, acc = evaluate(model, new_loader, criterion, device)
    print(f"Nowy dataset: loss={loss:.4f}, acc={acc:.4f}")


if __name__ == "__main__":
    main()
