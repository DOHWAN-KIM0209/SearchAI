import os
import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

DATA_DIR = "data_crops/labeled"
SAVE_PATH = "best_vgg_fall_cctv.pt"

BATCH = 32
EPOCHS = 20
LR = 1e-5
VAL_RATIO = 0.2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_transforms():
    return {
        "train": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.GaussianBlur(3),
            transforms.ToTensor(),
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
    }

def main():
    tf = get_transforms()
    full_dataset = datasets.ImageFolder(DATA_DIR, transform=tf["train"])

    val_size = int(len(full_dataset) * VAL_RATIO)
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    val_set.dataset.transform = tf["val"]

    train_loader = DataLoader(train_set, batch_size=BATCH, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH)

    print("[INFO] Train:", len(train_set), " Val:", len(val_set))

    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

    # partial fine-tuning
    for param in model.features[:-5]:
        param.requires_grad = False
    for param in model.features[-5:]:
        param.requires_grad = True

    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for imgs, labels in tqdm(train_loader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pred = out.argmax(1)
            correct += (pred == labels).sum().item()
            total += len(labels)

        train_acc = correct / total

        # validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                loss = criterion(out, labels)

                val_loss += loss.item()
                pred = out.argmax(1)
                val_correct += (pred == labels).sum().item()
                val_total += len(labels)

        val_acc = val_correct / val_total

        print(f"[Epoch {epoch+1}/{EPOCHS}] TrainAcc={train_acc:.4f}, ValAcc={val_acc:.4f}, ValLoss={val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print("[✔] Model Saved.")

    print("Training finished. Saved at:", SAVE_PATH)


if __name__ == "__main__":
    main()
