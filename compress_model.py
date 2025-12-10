import copy
import torch
from torch import nn
import torch.nn.utils.prune as prune
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
import os

# ==========================
# 1. Dataset
# ==========================
DATA_DIR = "data"
VAL_SPLIT = 0.2
BATCH_SIZE = 32

class DogsCatsDataset(Dataset):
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

def get_val_loader():
    root = Path(DATA_DIR)
    cat_dir = root / "cat"
    dog_dir = root / "dog"

    samples = []
    for label, d in enumerate([cat_dir, dog_dir]):
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            for p in d.glob(ext):
                samples.append((p, label))

    n_total = len(samples)
    n_val = int(n_total * VAL_SPLIT)
    val_samples = samples[-n_val:]

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_dataset = DogsCatsDataset(val_samples, transform=val_transform)
    return DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==========================
# 2. Model
# ==========================
def create_model_resnet18(num_classes=2):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# ==========================
# 3. Pruning
# ==========================
def apply_pruning(model, amount=0.7):
    model = copy.deepcopy(model)
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")
    return model

# ==========================
# 4. Dynamic quantization
# ==========================
def apply_dynamic_quantization(model):
    model_cpu = copy.deepcopy(model).cpu().eval()
    qmodel = torch.ao.quantization.quantize_dynamic(
        model_cpu, {nn.Linear}, dtype=torch.qint8
    )
    return qmodel

# ==========================
# 5. Eval
# ==========================
def evaluate(model, loader, device=torch.device("cpu")):
    model.to(device).eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

# ==========================
# 6. Main
# ==========================
def main():
    val_loader = get_val_loader()

    # --- Load FP32 ---
    model = create_model_resnet18()
    model.load_state_dict(torch.load("resnet18_dogs_cats_fp32.pth", map_location="cpu"))
    print("FP32 model loaded")
    acc_fp32 = evaluate(model, val_loader)
    print(f"FP32 accuracy: {acc_fp32:.4f}")

    # --- Pruning 70% ---
    model_pruned = apply_pruning(model, amount=0.7)
    acc_pruned = evaluate(model_pruned, val_loader)
    print(f"Pruned 70% accuracy: {acc_pruned:.4f}")

    # --- Dynamic quantization INT8 ---
    model_pruned_int8 = apply_dynamic_quantization(model_pruned)
    acc_int8 = evaluate(model_pruned_int8, val_loader)
    print(f"Pruned+Dynamic INT8 accuracy: {acc_int8:.4f}")

    # --- Save models ---
    torch.save(model_pruned.state_dict(), "resnet18_pruned70.pth")
    torch.save(model_pruned_int8.state_dict(), "resnet18_pruned70_dynamic_int8.pth")
    print("Models saved: resnet18_pruned70.pth, resnet18_pruned70_dynamic_int8.pth")

if __name__ == "__main__":
    main()