import os
from pathlib import Path
from torchvision.datasets import CIFAR10
from torchvision import transforms

def main():

    # Define Paths

    root = Path("vit-data")
    train_root = root/"train"
    val_root = root/"val"

    # Ensure class folders exist

    for split_root in [train_root, val_root]:
        for cls in ["airplane", "cat", "dog"]:
            (split_root / cls).mkdir(parents = True, exist_ok = True)

    # CIFAR-10 settings

    cifar_root = Path("cifar-data")
    target_labels = {0: "airplane", 1: "cat", 2: "dog"}

    num_train_per_class = 50
    num_val_per_class = 20

    # Load CIFAR-10

    train_ds = CIFAR10(root=str(cifar_root), train = True, download = True)
    val_ds = CIFAR10(root=str(cifar_root), train = False, download = True)

    # Save images from datasets to folder

    def save_split(ds, split_root: Path, num_per_class: int, split_name:str):
        counters = {name: 0 for name in target_labels.values()}
        for img, label in ds:
            if label not in target_labels:
                continue
            cls_name = target_labels[label]
            if counters[cls_name] >= num_per_class:
                if all(counters[c] >= num_per_class for c in counters):
                    break
                else:
                    continue
            out_dir = split_root / cls_name
            filename = f"{cls_name}_{split_name}_{counters[cls_name]:03d}.png"
            out_path = out_dir / filename

            img.save(out_path)
            counters[cls_name] += 1
        print(f"[INFO] {split_name}: saved per-class counts:", counters)

    # Save train and val splits

    save_split(train_ds, train_root, num_train_per_class, "train")
    save_split(val_ds, val_root, num_val_per_class, "val")


    print("\n[DONE] Tiny ViT dataset ready under vit-data/")
    print("Structure:")
    print(" vit-data/train/{airplane,cat,dog}")
    print(" vit-data/val/{airplane,cat,dog}")

if __name__ == "__main__":
    main()
