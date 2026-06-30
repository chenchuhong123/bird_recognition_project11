import os
import pickle
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ==================== 配置路径 ====================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "nabirds")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

print("="*50)
print("开始执行 NABirds 数据集探索与测试...")
print(f"数据集路径: {RAW_DATA_DIR}")
print("="*50)

# ==================== 1. 读取映射文件 ====================
def load_mapping(filepath):
    with open(filepath, 'r', encoding="utf-8") as f:
        lines = f.readlines()
    res = []
    for line in lines:
        parts = line.strip().split(maxsplit=1)
        res.append(parts)
    return res

images_list = load_mapping(os.path.join(RAW_DATA_DIR, "images.txt"))
id_to_path = {idx: path for idx, path in images_list}

labels_list = load_mapping(os.path.join(RAW_DATA_DIR, "image_class_labels.txt"))
id_to_label = {idx: int(label) for idx, label in labels_list}

split_list = load_mapping(os.path.join(RAW_DATA_DIR, "train_test_split.txt"))
id_to_split = {idx: int(is_train) for idx, is_train in split_list}

# 修复classes.txt多空格/多字段解包报错
classes_list = load_mapping(os.path.join(RAW_DATA_DIR, "classes.txt"))
id_to_classname = {}
for idx_str, class_name in classes_list:
    id_to_classname[int(idx_str)] = class_name

# ==================== 2. 统计信息 ====================
print("\n--- 数据索引构建成功！统计如下 ---")
total_images = len(id_to_path)
total_classes = len(id_to_classname)
print(f"✅ 总图片数量: {total_images}")
print(f"✅ 总鸟类类别数: {total_classes}")

train_ids = [img_id for img_id, split in id_to_split.items() if split == 1]
test_ids = [img_id for img_id, split in id_to_split.items() if split == 0]
print(f"✅ 训练集图片数: {len(train_ids)}")
print(f"✅ 测试集图片数: {len(test_ids)}")

# ==================== 3. 保存元数据 ====================
print("\n--- 正在保存预处理索引文件 (.pkl) ---")
processed_data = {
    'id_to_path': id_to_path,
    'id_to_label': id_to_label,
    'id_to_split': id_to_split,
    'id_to_classname': id_to_classname,
    'train_ids': train_ids,
    'test_ids': test_ids
}
save_path = os.path.join(PROCESSED_DIR, "nabirds_meta.pkl")
with open(save_path, 'wb') as f:
    pickle.dump(processed_data, f)
print(f"✅ 元数据已保存至: {save_path}")

# ==================== 4. 图片完整性抽查 ====================
print("\n--- 正在进行图片完整性抽查 (随机抽100张)... ---")
sample_ids = random.sample(list(id_to_path.keys()), min(100, len(id_to_path)))
corrupted = 0
for img_id in sample_ids:
    full_path = os.path.join(RAW_DATA_DIR, "images", id_to_path[img_id])
    try:
        with Image.open(full_path) as img:
            pass
    except Exception:
        corrupted += 1
if corrupted == 0:
    print("✅ 抽样的100张图片全部完整无损！")
else:
    print(f"❌ 发现 {corrupted} 张损坏图片。")

# ==================== 5. 可视化展示 6 张图片 ====================
print("\n--- 正在生成数据可视化样例 (展示6张随机图片) ... ---")
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()

show_ids = random.sample(train_ids, min(6, len(train_ids)))
for i, img_id in enumerate(show_ids):
    full_path = os.path.join(RAW_DATA_DIR, "images", id_to_path[img_id])
    img = Image.open(full_path)
    label_id = id_to_label[img_id]
    class_name = id_to_classname[label_id]
    axes[i].imshow(img)
    axes[i].set_title(f"{class_name} (ID:{label_id})", fontsize=10)
    axes[i].axis('off')

plt.tight_layout()
save_img_path = os.path.join(PROJECT_ROOT, "data_visualization.png")
plt.savefig(save_img_path, dpi=150)
print(f"✅ 可视化图片已保存至: {save_img_path}")
plt.show()

print("\n" + "="*50)
print("🎉 数据探索全部执行完成！无报错。")
print("="*50)