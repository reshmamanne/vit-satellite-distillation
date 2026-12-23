import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

print("--- Day 2: Downloading & Setting Up EuroSAT Dataset ---")

# Preprocessing pipeline for Vision Transformers (224x224 RGB)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Download EuroSAT dataset into C:\4fp\data
dataset = datasets.EuroSAT(root="./data", download=True, transform=transform)

# 80% Train / 20% Validation split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)

print(f"Total Dataset Images: {len(dataset)}")
print(f"Training Subset     : {len(train_dataset)} images")
print(f"Validation Subset   : {len(val_dataset)} images")
print(f"Number of Classes   : {len(dataset.classes)}")
print(f"Class Names         : {dataset.classes}")
print("\n[SUCCESS] Day 2 Dataset Preparation Complete!")