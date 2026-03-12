import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image

# =====================
# CONFIG
# =====================

DATASET_PATH = Path("data/raw/images")
BATCH_SIZE = 4
EPOCHS = 12
IMG_SIZE = 224
MODEL_DIR = Path("models/checkpoints")
MODEL_OUT = MODEL_DIR / "seal_model.pt"
RESUME_FROM = MODEL_DIR / "latest_checkpoint.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =====================
# DATA TRANSFORMS
# =====================

# ImageNet mean/std — required since we're using pretrained MobileNetV3 weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.2
    ),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    ),
    transforms.GaussianBlur(3),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# =====================
# DATASET
# =====================
# The capture tool saves to  dataset/images/<seal>/<variant>/<file>.jpg
# We want the canonical SEAL as the class label, not the variant subfolder.
# SealDataset walks seal/variant/** and maps every image to its parent seal name.

class SealDataset(Dataset):
    EXTENSIONS = {".jpg", ".jpeg", ".png"}

    def __init__(self, root: Path, transform=None):
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        # Collect all canonical seal names (top-level dirs)
        seal_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        self.classes = [d.name for d in seal_dirs]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        for seal_dir in seal_dirs:
            label = self.class_to_idx[seal_dir.name]
            # Walk all files recursively (catches any variant subfolders)
            for img_path in seal_dir.rglob("*"):
                if img_path.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
    epoch: int,
    class_names: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "classes": class_names,
        "img_size": IMG_SIZE,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
    }, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler,
) -> int:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    return int(checkpoint["epoch"]) + 1


# =====================
# LOAD DATASET
# =====================

# Build two independent dataset objects so transforms never bleed between splits
full_train = SealDataset(DATASET_PATH, transform=train_transforms)
full_val   = SealDataset(DATASET_PATH, transform=val_transforms)

class_names = full_train.classes
num_classes = len(class_names)
print(f"Classes ({num_classes}):", class_names)

n = len(full_train)
if n < 2:
    raise RuntimeError(
        f"Need at least 2 images in '{DATASET_PATH}' to create train/validation splits; found {n}."
    )

train_size = int(0.9 * n)
val_size   = n - train_size
if train_size == 0 or val_size == 0:
    raise RuntimeError(
        f"Dataset split is invalid for {n} images (train={train_size}, val={val_size}). "
        "Add more images before training."
    )

# Use fixed indices so train/val splits are identical across both dataset objects
indices = torch.randperm(n).tolist()
train_indices = indices[:train_size]
val_indices   = indices[train_size:]

from torch.utils.data import Subset
train_dataset = Subset(full_train, train_indices)
val_dataset   = Subset(full_val,   val_indices)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train samples: {len(train_dataset)}  |  Val samples: {len(val_dataset)}")

# =====================
# MODEL
# =====================

model = models.mobilenet_v3_small(weights="DEFAULT")

# Replace final classifier layer to match our class count
model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
model = model.to(device)

# =====================
# TRAINING SETUP
# =====================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

start_epoch = 0
if RESUME_FROM.exists():
    start_epoch = load_checkpoint(RESUME_FROM, model, optimizer, scheduler)
    print(f"Resuming from checkpoint: {RESUME_FROM} (starting at epoch {start_epoch + 1})")

# =====================
# TRAIN LOOP
# =====================

try:
    for epoch in range(start_epoch, EPOCHS):

        # --- Training ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total   += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc  = 100 * correct / total
        avg_loss   = running_loss / len(train_loader)

        # --- Validation ---
        model.eval()
        val_correct = 0
        val_total   = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total   += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        scheduler.step()

        print(f"Epoch {epoch+1}/{EPOCHS}  |  "
              f"Loss: {avg_loss:.4f}  |  "
              f"Train acc: {train_acc:.2f}%  |  "
              f"Val acc: {val_acc:.2f}%  |  "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        epoch_checkpoint = MODEL_DIR / f"seal_model_epoch_{epoch + 1:02d}.pt"
        save_checkpoint(epoch_checkpoint, model, optimizer, scheduler, epoch, class_names)
        save_checkpoint(RESUME_FROM, model, optimizer, scheduler, epoch, class_names)
        save_checkpoint(MODEL_OUT, model, optimizer, scheduler, epoch, class_names)
        print(f"Saved checkpoints: {epoch_checkpoint.name}, {RESUME_FROM.name}, {MODEL_OUT.name}")

except KeyboardInterrupt:
    print("\nTraining interrupted by user. Latest checkpoint remains available for resume.")

# =====================
# SAVE MODEL
# =====================
print("Latest model checkpoint:", MODEL_OUT)
