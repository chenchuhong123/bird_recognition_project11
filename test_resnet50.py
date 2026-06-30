import os
import pickle
import time
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import numpy as np
from tqdm import tqdm

# ==================== 配置 ====================
# 修正：项目根目录是当前脚本的上一级再上一级（scripts/pytorch/ -> 项目根目录）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "nabirds")
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "pytorch", "best_model.pth")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "pytorch")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 64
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
test_ids_all = meta['test_ids']  # 官方测试集全部 ID

# 随机抽取 5000 张（保证与之前一致）
random.seed(42)
test_ids = random.sample(test_ids_all, 5000)

print(f"✅ 本次随机抽取测试图片数: {len(test_ids)}")

# ==================== 定义测试 Dataset ====================
class NABirdsTestDataset(Dataset):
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
        label = id_to_label[img_id]  # 原始标签 1~1011
        if self.transform:
            image = self.transform(image)
        return image, label - 1, img_id  # 标签减1转为 0~1010

# ==================== 数据预处理（仅归一化，无增强）====================
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = NABirdsTestDataset(test_ids, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==================== 加载模型 ====================
print("🧠 正在加载训练好的模型...")
model = models.resnet50(weights=None)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, NUM_CLASSES)

checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(DEVICE)
model.eval()

print(f"✅ 模型加载成功！最佳验证准确率: {checkpoint.get('best_val_acc', 'N/A')}")

# ==================== 在测试集上推理 ====================
print("\n🚀 开始在测试集上推理（5000张）...")
start_time = time.time()

all_img_ids = []
all_true_labels = []
all_pred_labels = []
all_confidences = []

with torch.no_grad():
    loop = tqdm(test_loader, desc="Testing")
    for images, labels, img_ids in loop:
        images = images.to(DEVICE)
        outputs = model(images)
        
        # 计算 Softmax 概率
        probs = torch.softmax(outputs, dim=1)
        confidences, preds = torch.max(probs, dim=1)
        
        # 保存结果（img_ids 是元组，直接 extend）
        all_img_ids.extend(img_ids)
        all_true_labels.extend(labels.tolist())
        all_pred_labels.extend(preds.tolist())
        all_confidences.extend(confidences.tolist())

elapsed = time.time() - start_time
print(f"✅ 推理完成！耗时: {elapsed:.2f} 秒")

# ==================== 计算测试集准确率 ====================
correct = sum([1 for true, pred in zip(all_true_labels, all_pred_labels) if true == pred])
total = len(all_true_labels)
test_acc = correct / total
print(f"\n🎯 测试集总体准确率 (Top-1): {test_acc:.4f} ({correct}/{total})")

# ==================== 保存预测结果 ====================
predictions = {
    'img_ids': all_img_ids,
    'true_labels': all_true_labels,
    'pred_labels': all_pred_labels,
    'confidences': all_confidences,
    'test_accuracy': test_acc
}

save_path = os.path.join(OUTPUT_DIR, "test_predictions.pkl")
with open(save_path, "wb") as f:
    pickle.dump(predictions, f)

print(f"📁 预测结果已保存至: {save_path}")
print("=" * 50)