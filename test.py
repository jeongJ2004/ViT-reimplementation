import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from data.data_cifar10 import test_loader
from model.vit import ViT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    model = ViT(
            img_size=224,
            patch_size=16,
            num_classes=10,
            embed_dim=768,
            num_head=12,
            depth=12,
            mlp_dim=3072,
            dropout=0.0).to(device)

    model.load_state_dict(torch.load("vit_b16_cifar10.pth", map_location=device))
    model.eval()

    correct, total = 0, 0

    with torch.no_grad():
        for imgs, lbls in tqdm(test_loader, desc="Testing"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(lbls).sum().item()
            total += lbls.size(0)

    print(f"Test Acc : {100 * correct / total:.2f}%")

    
