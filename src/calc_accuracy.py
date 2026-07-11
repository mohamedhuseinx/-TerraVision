"""
calc_accuracy.py — Quick accuracy comparison for Custom CNN vs ResNet50
"""
import sys
from pathlib import Path
import numpy as np
import torch

# Make sure src/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loading import get_dataloaders
from model import CustomCNN, build_resnet50, CLASS_NAMES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {device}\n")

# ── Load test set ───────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent
_, _, test_loader = get_dataloaders(
    str(BASE / "data/splits/train.csv"),
    str(BASE / "data/splits/val.csv"),
    str(BASE / "data/splits/test.csv"),
    batch_size=64, num_workers=0,
)

@torch.no_grad()
def evaluate(model):
    model.eval()
    correct = 0
    total = 0
    per_class_correct = [0] * len(CLASS_NAMES)
    per_class_total   = [0] * len(CLASS_NAMES)
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        for i in range(len(labels)):
            lbl = labels[i].item()
            per_class_total[lbl]   += 1
            if predicted[i].item() == lbl:
                per_class_correct[lbl] += 1
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)
    overall_acc = correct / total * 100
    per_class_acc = {
        CLASS_NAMES[i]: per_class_correct[i] / max(per_class_total[i], 1) * 100
        for i in range(len(CLASS_NAMES))
    }
    return overall_acc, per_class_acc


# ── Custom CNN ──────────────────────────────────────────────────────
print("=" * 55)
print("  Custom CNN")
print("=" * 55)
cnn = CustomCNN().to(device)
cnn_ckpt = str(BASE / "models/custom_cnn_final.pth")
state = torch.load(cnn_ckpt, map_location=device, weights_only=True)
cnn.load_state_dict(state, strict=False)
print(f"[INFO] Loaded: {cnn_ckpt}")
cnn_acc, cnn_per_class = evaluate(cnn)
print(f"\n  Overall Test Accuracy : {cnn_acc:.2f}%")
print("  Per-class Accuracy:")
for cls, acc in cnn_per_class.items():
    print(f"    {cls:<12} : {acc:.2f}%")


# ── ResNet50 ────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  ResNet50")
print("=" * 55)
resnet = build_resnet50(freeze_base=False).to(device)
resnet_ckpt = str(BASE / "models/resnet50_final.pth")
state = torch.load(resnet_ckpt, map_location=device, weights_only=True)
resnet.load_state_dict(state, strict=False)
print(f"[INFO] Loaded: {resnet_ckpt}")
resnet_acc, resnet_per_class = evaluate(resnet)
print(f"\n  Overall Test Accuracy : {resnet_acc:.2f}%")
print("  Per-class Accuracy:")
for cls, acc in resnet_per_class.items():
    print(f"    {cls:<12} : {acc:.2f}%")


# ── Summary ─────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  SUMMARY COMPARISON")
print("=" * 55)
print(f"  {'Model':<15} {'Accuracy':>10}")
print(f"  {'-'*25}")
print(f"  {'Custom CNN':<15} {cnn_acc:>9.2f}%")
print(f"  {'ResNet50':<15} {resnet_acc:>9.2f}%")
winner = "Custom CNN" if cnn_acc > resnet_acc else "ResNet50"
print(f"\n  ✔  Best model: {winner}  (+{abs(cnn_acc - resnet_acc):.2f}% difference)")
print("=" * 55)
