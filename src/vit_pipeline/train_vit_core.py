from typing import Dict, Any  # for config dict types
from pathlib import Path      # for filesystem paths
import random                 # for seeding Python RNG
import json                   # for saving metrics.json

import numpy as np            # for seeding + saving confusion matrix
import torch                  # core PyTorch

from torchvision import datasets, transforms                 # datasets + transforms
from torch.utils.data import DataLoader                      # DataLoader class
from transformers import ViTFeatureExtractor, ViTForImageClassification  # ViT pieces
from sklearn.metrics import classification_report, confusion_matrix      # metrics
import matplotlib.pyplot as plt                              # for confusion matrix image


def build_vit_dataloaders(
    data_cfg: Dict[str, Any],
    training_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
):
    """
    Create PyTorch DataLoaders for ViT training and validation
    using ImageFolder with simple transforms.
    """

    # ---- 1. Read paths and basic settings from config ----
    train_dir = Path(data_cfg.get("train_dir", "vit-data/train"))  # train folder
    val_dir = Path(data_cfg.get("val_dir", "vit-data/val"))        # val folder

    batch_size = training_cfg.get("batch_size", 8)                 # batch size
    num_workers = training_cfg.get("num_workers", 2)               # dataloader workers

    model_name = model_cfg.get("name", "google/vit-base-patch16-224")  # HF model name

    print(f"[DATA] Using model: {model_name}")
    print(f"[DATA] Train dir: {train_dir}")
    print(f"[DATA] Val dir: {val_dir}")
    print(f"[DATA] batch_size = {batch_size}, num_workers = {num_workers}")

    # ---- 2. Build transforms using ViTFeatureExtractor ----
    extractor = ViTFeatureExtractor.from_pretrained(model_name)    # load preprocessing config

    transform = transforms.Compose([
        transforms.Resize((224, 224)),                             # resize image
        transforms.ToTensor(),                                     # convert to tensor
        transforms.Normalize(                                      # normalize by ViT stats
            mean=extractor.image_mean,
            std=extractor.image_std,
        ),
    ])

    # ---- 3. Create datasets ----
    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=transform)

    # ---- 4. Create dataloaders ----
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # shuffle for training
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # no need to shuffle for validation
        num_workers=num_workers,
    )

    # ---- 5. Class names and counts ----
    class_names = train_dataset.classes   # list like ["airplane","cat","dog"]

    print(f"[DATA] Classes: {class_names}")
    print(f"[DATA] Train Samples: {len(train_dataset)}")
    print(f"[DATA] Val Samples: {len(val_dataset)}")

    return train_loader, val_loader, class_names


def run_vit_training(cfg: Dict[str, Any]) -> None:
    """
    High-level training entrypoint:
    - reads config blocks
    - selects device + seeds RNG
    - checks folders
    - builds dataloaders
    - trains ViT
    - evaluates on val
    - saves metrics + confusion matrix + model weights
    """

    print("[CORE] run_vit_training() - config summary")

    # ---- 1. Split config into blocks ----
    experiment_cfg = cfg.get("experiment", {})
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    training_cfg = cfg.get("training", {})
    logging_cfg = cfg.get("logging", {})

    print(" Experiment:", experiment_cfg)
    print(" Data:", data_cfg)
    print(" Model:", model_cfg)
    print(" Training:", training_cfg)
    print(" Logging:", logging_cfg)

    # ---- 2. Select device (keep your original simple logic) ----
    requested_device = training_cfg.get("device", "auto")
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)

    print(f"[CORE] Using device: {device}")

    # ---- 3. Set random seeds for reproducibility ----
    seed = experiment_cfg.get("seed", 42)
    print(f"[CORE] Setting random seed to: {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # ---- 4. Prepare important paths ----
    train_dir = Path(data_cfg.get("train_dir", "vit-data/train"))
    val_dir = Path(data_cfg.get("val_dir", "vit-data/val"))
    output_dir = Path(logging_cfg.get("output_dir", "outputs/vit"))
    models_dir = Path("models")

    print(f"[CORE] Train dir : {train_dir}")
    print(f"[CORE] Val dir : {val_dir}")
    print(f"[CORE] Output_dir : {output_dir}")
    print(f"[CORE] Models_dir : {models_dir}")

    # create output folders if missing
    for p in [output_dir, models_dir]:
        p.mkdir(parents=True, exist_ok=True)

    # ---- 5. Check if data folders exist ----
    missing = []
    if not train_dir.exists():
        missing.append(str(train_dir))
    if not val_dir.exists():
        missing.append(str(val_dir))

    if missing:
        print("\n[WARN] One or more data folders do not exist yet.")
        for m in missing:
            print(f"    Missing: {m}")
        print("    Create a small vit-data/{train,val}/... dataset and re-run.")
        return

    print("\n[CORE] Environment looks good. Building DataLoaders...")

    # ---- 6. Build DataLoaders ----
    train_loader, val_loader, class_names = build_vit_dataloaders(
        data_cfg=data_cfg,
        training_cfg=training_cfg,
        model_cfg=model_cfg,
    )

    print("[CORE] DataLoaders Ready.")
    print(f"[CORE] Classes: {class_names}")

    # ---- 7. Build ViT model, loss, optimizer ----
    model_name = model_cfg.get("name", "google/vit-base-patch16-224")
    num_classes = data_cfg.get("num_classes", 3)
    learning_rate = training_cfg.get("learning_rate", 2e-5)
    epochs = training_cfg.get("epochs", 3)

    print(f"[CORE] Building ViT model: {model_name} with {num_classes} classes")
    print(f"[CORE] Training for {epochs} epochs, lr={learning_rate}")

    model = ViTForImageClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # ---- 8. Training loop ----
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images).logits
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total if total > 0 else 0.0

        print(f"[TRAIN] Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}")

    # ---- 9. Validation loop ----
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images).logits
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

    # ---- 10. Metrics (report + confusion matrix) ----
    report = classification_report(
        all_targets,
        all_preds,
        target_names=class_names,
        output_dict=True,
    )
    conf_mat = confusion_matrix(all_targets, all_preds)

    print("[VAL] Classification report:")
    print(json.dumps(report, indent=2))
    print("[VAL] Confusion matrix:")
    print(conf_mat)

    # ---- 11. Save metrics + confusion matrix + model ----
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w") as f:
        json.dump(report, f, indent=2)

    np.save(output_dir / "confusion_matrix.npy", conf_mat)

    # plot and save confusion matrix image
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(conf_mat, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close(fig)

    # save model weights
    model_path = models_dir / "vit_model.pt"
    torch.save(model.state_dict(), model_path)

    print(f"[SAVE] Metrics saved to: {metrics_path}")
    print(f"[SAVE] Confusion matrix saved to: {output_dir / 'confusion_matrix.png'}")
    print(f"[SAVE] Model weights saved to: {model_path}")
    print("[DONE] ViT training + evaluation complete.")
