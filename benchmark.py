import torch
from torchvision import models
from pathlib import Path
import os
import time
from compress_model import create_model_resnet18, get_val_loader

# ==========================
# Ustawienia
# ==========================
DEVICE = torch.device("cpu")  # dynamiczna kwantyzacja działa tylko na CPU

# Modele do benchmarku
MODELS_INFO = [
    {"name": "FP32", "path": "resnet18_dogs_cats_fp32.pth", "dynamic": False},
    {"name": "Pruned30%", "path": "resnet18_dogs_cats_pruned.pth", "dynamic": False},
    {"name": "Pruned30%+Dynamic INT8", "path": "resnet18_dogs_cats_pruned_quantized.pth", "dynamic": True},
    {"name": "Pruned70%", "path": "resnet18_pruned70.pth", "dynamic": False},
    {"name": "Pruned70%+Dynamic INT8", "path": "resnet18_pruned70_dynamic_int8.pth", "dynamic": True},
]

# Dataloader walidacyjny
#_, val_loader = get_dataloaders()
val_loader = get_val_loader()

# ==========================
# Funkcje pomocnicze
# ==========================

def evaluate_accuracy(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out = model(imgs)
            _, preds = out.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

def get_model_size_mb(path):
    return os.path.getsize(path) / (1024 ** 2)

def measure_inference_time(model, loader, num_batches=20):
    model.eval()
    times = []
    with torch.no_grad():
        for i, (imgs, _) in enumerate(loader):
            if i >= num_batches:
                break
            imgs = imgs.to(DEVICE)
            start = time.time()
            _ = model(imgs)
            end = time.time()
            times.append(end - start)
    avg_time = sum(times) / len(times)
    return avg_time

# ==========================
# Benchmark
# ==========================

print(f"Benchmark na urządzeniu: {DEVICE}\n")

for info in MODELS_INFO:
    name = info["name"]
    path = info["path"]
    is_dynamic = info["dynamic"]

    # Tworzenie modelu
    model = create_model_resnet18(num_classes=2)
    if is_dynamic:
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )

    # Ładowanie wag
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)

    # Accuracy
    acc = evaluate_accuracy(model, val_loader)

    # Rozmiar
    size_mb = get_model_size_mb(path)

    # Średni czas inferencji na batchu
    avg_time = measure_inference_time(model, val_loader)

    print(f"{name}: acc={acc:.4f}, size={size_mb:.2f} MB, avg_batch_time={avg_time*1000:.2f} ms")