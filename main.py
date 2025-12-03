import os
import copy
import random
from pathlib import Path

from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torch.nn.utils.prune as prune

# próba importu quantize_dynamic z nowego i starego API
try:
    from torch.ao.quantization import quantize_dynamic
except ImportError:
    from torch.quantization import quantize_dynamic


# ==========================
# 1. Konfiguracja
# ==========================

# Katalog, w którym masz dwa foldery: "cat" i "dog"
# np. data/cat, data/dog
DATA_DIR = "data"

VAL_SPLIT = 0.2           # 20% danych na walidację
BATCH_SIZE = 32
EPOCHS = 3                # na początek mało, żeby szybciej szło
LEARNING_RATE = 1e-4
RANDOM_SEED = 42


# ==========================
# 2. Dataset + podział train/val
# ==========================

class DogsCatsDataset(Dataset):
    """
    Dataset oparty na liście próbek:
    samples = [(Path, label), ...]
    label: 0 = kot, 1 = pies
    """

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label


def get_dataloaders():
    """
    - Wczytuje wszystkie .jpg z data/cat i data/dog
    - Tworzy listę (Path, label)
    - Losowo dzieli na train/val
    - Zwraca DataLoadery
    """

    root = Path(DATA_DIR)
    cat_dir = root / "cat"
    dog_dir = root / "dog"

    if not cat_dir.exists() or not dog_dir.exists():
        raise RuntimeError(
            f"Nie znaleziono folderów 'cat' i 'dog' w {DATA_DIR}. "
            f"Sprawdź strukturę katalogów."
        )

    samples = []

    def add_images_from_dir(directory: Path, label: int):
        exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
        for ext in exts:
            for path in directory.glob(ext):
                samples.append((path, label))

    # Koty = 0
    add_images_from_dir(cat_dir, 0)
    # Psy = 1
    add_images_from_dir(dog_dir, 1)


    if len(samples) == 0:
        raise RuntimeError("Nie znaleziono żadnych plików .jpg w cat/ i dog/")

    # Losowe wymieszanie, ale deterministyczne (seed)
    random.seed(RANDOM_SEED)
    random.shuffle(samples)

    n_total = len(samples)
    n_val = int(n_total * VAL_SPLIT)
    n_train = n_total - n_val

    train_samples = samples[:n_train]
    val_samples = samples[n_train:]

    print(f"Liczba obrazów: {n_total} (train: {n_train}, val: {n_val})")

    # Preprocessing:
    # - zmiana rozmiaru na 224x224
    # - zamiana na tensor
    # - normalizacja jak dla modeli ImageNet
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = DogsCatsDataset(train_samples, transform=train_transform)
    val_dataset = DogsCatsDataset(val_samples, transform=val_transform)

    train_loader = DataLoader(train_dataset,
                              batch_size=BATCH_SIZE,
                              shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_dataset,
                            batch_size=BATCH_SIZE,
                            shuffle=False,
                            num_workers=0)

    return train_loader, val_loader


# ==========================
# 3. Model ResNet18
# ==========================

def create_model_resnet18(num_classes=2):
    """
    Tworzy ResNet18 wstępnie wytrenowany na ImageNet,
    podmienia ostatnią warstwę na 2 klasy (pies/kot).
    """
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Podmiana ostatniej warstwy (fully-connected)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


# ==========================
# 4. Trenowanie i ewaluacja
# ==========================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Ewaluacja – model jest już na odpowiednim urządzeniu,
    tutaj przenosimy tylko dane.
    """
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

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


# ==========================
# 5. Pruning
# ==========================

def apply_pruning(model, amount=0.3):
    """
    Pruning L1 – wyzerowanie 'amount' wag w każdej warstwie Conv2d/Linear.
    Uwaga: liczba parametrów (kształty) zostają takie same,
    ale część wag jest równa zero.
    """
    model = copy.deepcopy(model)
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            prune.l1_unstructured(module, name="weight", amount=amount)
            # usunięcie atrybutów 'weight_orig', 'weight_mask'
            prune.remove(module, "weight")
    return model


# ==========================
# 6. Kwantyzacja (dynamiczna)
# ==========================

def apply_dynamic_quantization(model):
    """
    Dynamiczna kwantyzacja wag dla warstw Linear (INT8).
    Działa tylko na CPU.
    """
    model_cpu = copy.deepcopy(model).cpu().eval()
    # quantize_dynamic zwraca nowy model
    qmodel = quantize_dynamic(
        model_cpu,
        {nn.Linear},
        dtype=torch.qint8
    )
    return qmodel


# ==========================
# 7. Funkcje pomocnicze (parametry, rozmiar)
# ==========================

def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model, path="temp_model.pth"):
    torch.save(model.state_dict(), path)
    size_mb = os.path.getsize(path) / (1024 ** 2)
    os.remove(path)
    return size_mb


# ==========================
# 8. Główna logika projektu
# ==========================

def main():
    # Urządzenie
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Używane urządzenie:", device)

    # Dataloadery
    train_loader, val_loader = get_dataloaders()

    # Model bazowy FP32
    model = create_model_resnet18(num_classes=2)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Liczba uczących się parametrów (FP32, przed treningiem):",
          count_trainable_params(model))
    print("Rozmiar modelu FP32 (przed treningiem) [MB]:",
          f"{get_model_size_mb(model):.2f}")

    # ----- Trenowanie -----
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader,
                                                criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"[Epoch {epoch+1}/{EPOCHS}] "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

    # Zapis wytrenowanego modelu FP32
    torch.save(model.state_dict(), "resnet18_dogs_cats_fp32.pth")
    print("Zapisano model FP32 do resnet18_dogs_cats_fp32.pth")

    # Do porównania będziemy używać modeli na CPU
    base_model_cpu = copy.deepcopy(model).cpu().eval()

    # Ewaluacja modelu FP32 na CPU
    val_loss_fp32, val_acc_fp32 = evaluate(base_model_cpu, val_loader,
                                           criterion, device=torch.device("cpu"))
    size_fp32 = get_model_size_mb(base_model_cpu)

    print("\n=== WYNIKI MODEL FP32 ===")
    print(f"Accuracy (val): {val_acc_fp32:.4f}")
    print(f"Rozmiar pliku:  {size_fp32:.2f} MB")

    # ----- Pruning -----
    pruned_model = apply_pruning(base_model_cpu, amount=0.3)
    val_loss_pruned, val_acc_pruned = evaluate(pruned_model, val_loader,
                                               criterion, device=torch.device("cpu"))
    size_pruned = get_model_size_mb(pruned_model)

    print("\n=== WYNIKI MODEL PRUNED (tylko pruning, FP32) ===")
    print(f"Accuracy (val): {val_acc_pruned:.4f}")
    print(f"Rozmiar pliku:  {size_pruned:.2f} MB "
          "(uwaga: rozmiar zwykle podobny, bo pruning wyzerowuje wagi)")

    # ----- Kwantyzacja (dynamiczna) -----
    q_model = apply_dynamic_quantization(pruned_model)

    val_loss_q, val_acc_q = evaluate(q_model, val_loader,
                                     criterion, device=torch.device("cpu"))
    size_q = get_model_size_mb(q_model)

    print("\n=== WYNIKI MODEL PRUNED + QUANTIZED (INT8 Linear) ===")
    print(f"Accuracy (val): {val_acc_q:.4f}")
    print(f"Rozmiar pliku:  {size_q:.2f} MB")

    # Proste porównanie
    print("\n=== PORÓWNANIE PODSUMOWUJĄCE ===")
    print(f"FP32:         acc={val_acc_fp32:.4f}, size={size_fp32:.2f} MB")
    print(f"Pruned:       acc={val_acc_pruned:.4f}, size={size_pruned:.2f} MB")
    print(f"Pruned+INT8:  acc={val_acc_q:.4f}, size={size_q:.2f} MB")
    torch.save(pruned_model.state_dict(), "resnet18_dogs_cats_pruned.pth")
    torch.save(q_model.state_dict(), "resnet18_dogs_cats_pruned_quantized.pth")


if __name__ == "__main__":
    main()

