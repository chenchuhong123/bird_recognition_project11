import os
import pickle
import random
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from tqdm import tqdm

# ==================== 配置（适配你的目录结构，仅修改PROJECT_ROOT） ====================
# __file__ = scripts/pytorch/train_resnet50.py
# ../.. 向上跳两层，定位到 BIRD_RECOGNITION_PROJECT 项目根目录
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "nabirds")
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "pytorch")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ★★★ 总轮数20轮，断点续训保留之前训练结果 ★★★
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_CLASSES = 1011
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 使用设备: {DEVICE}")

# ==================== 加载元数据 ====================
print("📂 加载数据索引...")
with open(PROCESSED_PATH, "rb") as f:
    meta = pickle.load(f)

id_to_path = meta['id_to_path']
id_to_label = meta['id_to_label']
id_to_split = meta['id_to_split']
id_to_classname = meta['id_to_classname']
train_ids = meta['train_ids']
test_ids = meta['test_ids']

random.seed(42)
random.shuffle(train_ids)
split_idx = int(len(train_ids) * 0.9)
train_ids_sub = train_ids[:split_idx]
val_ids = train_ids[split_idx:]

print(f"✅ 总类别数: {NUM_CLASSES}")
print(f"✅ 训练集图片数: {len(train_ids_sub)}")
print(f"✅ 验证集图片数: {len(val_ids)}")
print(f"✅ 测试集图片数: {len(test_ids)}")

# ==================== 定义 Dataset ====================
class NABirdsDataset(Dataset):
    def __init__(self, img_ids, transform=None):
        self.img_ids = img_ids
        self.transform = transform

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        rel_path = id_to_path[img_id]
        full_path = os.path.join(DATA_DIR, "images", rel_path)
        image = Image.open(full_path).convert("RGB")
        label = id_to_label[img_id]
        if self.transform:
            image = self.transform(image)
        return image, label - 1

# ==================== 数据增强 ====================
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = NABirdsDataset(train_ids_sub, transform=train_transform)
val_dataset = NABirdsDataset(val_ids, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==================== 构建模型 ====================
print("🧠 正在加载预训练 ResNet-50 模型...")
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

# ==================== ★★★ 断点续训：完全保留你之前训练的权重，不会丢失已跑轮次 ★★★ ====================
checkpoint_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
start_epoch = 1
best_val_acc = 0.0

if os.path.exists(checkpoint_path):
    print(f"📂 检测到已保存的权重文件，正在加载历史训练成果...")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_acc = checkpoint['best_val_acc']
    print(f"✅ 成功加载！将从第 {start_epoch} 轮继续训练，当前最佳准确率: {best_val_acc:.4f}")
else:
    print("📂 未找到历史权重，从头开始训练。")

# ==================== 训练循环 ====================
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

print(f"\n🚀 开始训练（共 {EPOCHS} 轮，从第 {start_epoch} 轮起跑）...")

for epoch in range(start_epoch, EPOCHS + 1):
    start_time = time.time()

    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
    for images, labels in loop:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()
        loop.set_postfix(loss=loss.item(), acc=(predicted == labels).sum().item() / labels.size(0))

    epoch_train_loss = train_loss / train_total
    epoch_train_acc = train_correct / train_total

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        loop = tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Val]")
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
            loop.set_postfix(loss=loss.item(), acc=(predicted == labels).sum().item() / labels.size(0))

    epoch_val_loss = val_loss / val_total
    epoch_val_acc = val_correct / val_total

    history['train_loss'].append(epoch_train_loss)
    history['train_acc'].append(epoch_train_acc)
    history['val_loss'].append(epoch_val_loss)
    history['val_acc'].append(epoch_val_acc)

    elapsed = time.time() - start_time
    print(f"Epoch {epoch} | 耗时: {elapsed:.2f}s")
    print(f"  Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
    print(f"  Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.4f}")

    scheduler.step()

    if epoch_val_acc > best_val_acc:
        best_val_acc = epoch_val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'num_classes': NUM_CLASSES,
        }, checkpoint_path)
        print(f"  ✅ 验证集准确率提升! 已保存最佳模型 (Acc: {best_val_acc:.4f})")

# 保存最终历史
history_path = os.path.join(CHECKPOINT_DIR, "history.pkl")
with open(history_path, "wb") as f:
    pickle.dump(history, f)

print("\n" + "="*50)
print(f"🎉 训练完成！最佳验证集准确率: {best_val_acc:.4f}")
print(f"📁 模型权重已保存至: {checkpoint_path}")
print(f"📁 训练历史已保存至: {history_path}")
print("="*50)