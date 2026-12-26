"""Étape 5b — Fine-tuner un CNN pré-entraîné (timm) sur tes gestes.

Le principe du transfer learning :
  - on part d'un CNN déjà entraîné sur ImageNet (1,3 M d'images, 1000 classes),
    qui sait déjà reconnaître bords, textures, formes ;
  - on remplace sa dernière couche par une couche à N classes (tes gestes) ;
  - phase 1 : on n'entraîne QUE cette nouvelle tête (le reste est gelé) ;
  - phase 2 : on dégèle tout et on affine avec un petit learning rate.

Lancer :  python -m gestures.train
Sur Mac M1/M2/M3, PyTorch utilise le GPU Apple (« mps ») automatiquement.
"""

import argparse
import json
import time
from pathlib import Path

import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "crops"
OUT = ROOT / "models"
MODEL_NAME = "mobilenetv3_large_100"  # léger et rapide ; essaie aussi "resnet18"


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loaders(batch, size=224):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # stats ImageNet
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),          # main gauche ↔ main droite
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.02),  # lumière de ta webcam ≠ HaGRID
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.ImageFolder(DATA / "train", train_tf)
    val_ds = datasets.ImageFolder(DATA / "val", val_tf)
    return (DataLoader(train_ds, batch, shuffle=True, num_workers=2),
            DataLoader(val_ds, batch, num_workers=2), train_ds.classes)


def run_epoch(model, loader, dev, loss_fn, opt=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def confusion(model, loader, dev, n):
    m = torch.zeros(n, n, dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(dev)).argmax(1).cpu()
            for t, p in zip(y, pred):
                m[t, p] += 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--full-epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    if not (DATA / "train").exists():
        raise SystemExit("Pas de données dans data/crops : lance d'abord "
                         "python -m gestures.prepare_data")
    dev = device()
    train_dl, val_dl, classes = loaders(args.batch)
    print(f"Appareil : {dev} · classes : {classes}")
    print(f"{len(train_dl.dataset)} images d'entraînement, {len(val_dl.dataset)} de validation")

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=len(classes)).to(dev)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Phase 1 : seule la tête (classifier) apprend
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.get_classifier().parameters(), lr=1e-3)
    best = 0.0
    OUT.mkdir(exist_ok=True)

    def epoch_loop(n, phase):
        nonlocal best
        for e in range(1, n + 1):
            t = time.perf_counter()
            tr_loss, tr_acc = run_epoch(model, train_dl, dev, loss_fn, opt)
            va_loss, va_acc = run_epoch(model, val_dl, dev, loss_fn)
            print(f"[{phase} {e}/{n}] train {tr_acc:.1%} (loss {tr_loss:.3f}) · "
                  f"val {va_acc:.1%} (loss {va_loss:.3f}) · {time.perf_counter() - t:.0f}s")
            if va_acc > best:
                best = va_acc
                torch.save(model.state_dict(), OUT / "gestures.pt")

    epoch_loop(args.head_epochs, "tête")

    # Phase 2 : tout le réseau apprend, doucement
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    epoch_loop(args.full_epochs, "complet")

    (OUT / "gestures.json").write_text(json.dumps({"model": MODEL_NAME, "classes": classes}))
    model.load_state_dict(torch.load(OUT / "gestures.pt", map_location=dev))
    m = confusion(model, val_dl, dev, len(classes))
    print(f"\nMeilleure précision en validation : {best:.1%}")
    print("Matrice de confusion (lignes = vrai geste, colonnes = prédiction) :")
    print("            " + " ".join(f"{c[:6]:>6}" for c in classes))
    for c, row in zip(classes, m.tolist()):
        print(f"{c[:10]:>10}  " + " ".join(f"{v:>6}" for v in row))
    print(f"\nModèle sauvegardé dans {OUT / 'gestures.pt'}")


if __name__ == "__main__":
    main()
