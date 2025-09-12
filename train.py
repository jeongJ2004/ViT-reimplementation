import torch      

import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from data.data_cifar10 import train_loader, test_loader
from model.vit import ViT

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_train_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(0.0,
                   float(num_train_steps - current_step)/
                   float(max(1, num_train_steps - num_warmup_steps)))
    return LambdaLR(optimizer, lr_lambda)


def train(model, loader, criterion, optimizer, epoch, scheduler):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for imgs, lbls in tqdm(loader, desc=f"Epoch {epoch} Train"):
        imgs, lbls = imgs.to(device), lbls.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * imgs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(lbls).sum().item()
        total += lbls.size(0)
    return running_loss / total, correct / total

def validate(model, loader, criterion, epoch):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc=f"Epoch {epoch} Validation"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            running_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(lbls).sum().item()
            total += lbls.size(0)
        return running_loss / total, correct / total


if __name__ == "__main__":
    model = ViT(img_size=224, patch_size=16, num_classes=10, embed_dim=768, num_head=12, depth=12, mlp_dim=3072, dropout=0.1).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01
    )
    criterion = nn.CrossEntropyLoss()

    epochs = 100
    num_train_steps = len(train_loader) * epochs
    num_warmup_steps = min(10000, int(0.1 * num_train_steps))
    
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_train_steps)

    for epoch in range(1, epochs+1):
        train_loss, train_acc = train(model, train_loader, criterion, optimizer, epoch, scheduler)
        val_loss, val_acc = validate(model, test_loader, criterion, epoch)

        print(f"Epoch {epoch} Train Loss = {train_loss:.4f}, Train Acc = {train_acc:.4f}, "
              f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
    
    torch.save(model.state_dict(), "vit_b16_cifar10.pth")

