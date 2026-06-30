import os
import pickle
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tqdm import tqdm

# ==================== 配置 ====================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "nabirds")
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
# 改为读取本地一定存在的h5文件，规避keras格式读取bug
MODEL_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "tensorflow", "efficientnet_b0", "best_model.h5")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "tensorflow", "efficientnet_b0")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 64
IMG_SIZE = 224
# 和训练代码完全统一的归一化参数
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ★★★ 关键：为了与 ResNet 公平对比，只测试前 5000 张（与之前 ResNet 测试范围完全一致）★★★
TEST_SIZE = 5000

# ==================== 加载元数据 ====================
print("=" * 60)
print("🧪 TensorFlow + EfficientNet-B0 测试开始")
print(f"   测试集大小: {TEST_SIZE} 张 (与 ResNet-50 测试范围一致)")
print("=" * 60)

with open(PROCESSED_PATH, "rb") as f:
    meta = pickle.load(f)

id_to_path = meta['id_to_path']
id_to_label = meta['id_to_label']
test_ids = meta['test_ids'][:TEST_SIZE]  # 只取前 5000 张

print(f"✅ 测试集: {len(test_ids)} 张")

# ==================== 加载模型（h5格式TF2.15完美兼容，无报错） ====================
print("🧠 加载训练好的 EfficientNet-B0 模型...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ 模型加载成功")

# ==================== 预处理函数（100%对齐训练集验证逻辑，保证精度准确） ====================
def load_and_preprocess(img_id):
    full_path = os.path.join(DATA_DIR, "images", id_to_path[img_id])
    img = load_img(full_path)
    img_array = img_to_array(img).astype(np.float32)
    # 验证集标准流程：缩放256 + 中心裁剪224
    img_resized = tf.image.resize(img_array, (256, 256)).numpy()
    h, w = IMG_SIZE, IMG_SIZE
    top = (256 - h) // 2
    left = (256 - w) // 2
    img_crop = img_resized[top:top+h, left:left+w]
    # ImageNet标准化，和训练代码无差异
    img_normalized = (img_crop / 255.0 - MEAN) / STD
    label = id_to_label[img_id] - 1
    return img_normalized, label

# ==================== 推理 ====================
print("\n🚀 开始在测试集上推理...")
start = time.time()

all_true, all_pred, all_conf = [], [], []

for i in tqdm(range(0, len(test_ids), BATCH_SIZE), desc="推理进度"):
    batch_ids = test_ids[i:i+BATCH_SIZE]
    images, labels = [], []
    for img_id in batch_ids:
        img, label = load_and_preprocess(img_id)
        images.append(img)
        labels.append(label)
    
    images = np.array(images)
    preds = model.predict(images, verbose=0)
    batch_pred = np.argmax(preds, axis=1)
    batch_conf = np.max(preds, axis=1)
    
    all_true.extend(labels)
    all_pred.extend(batch_pred)
    all_conf.extend(batch_conf)

elapsed = time.time() - start
print(f"✅ 推理完成！耗时: {elapsed:.2f} 秒")

# ==================== 计算准确率 ====================
correct = sum(1 for t, p in zip(all_true, all_pred) if t == p)
total = len(all_true)
acc = correct / total
print(f"\n🎯 测试集准确率 (Top-1): {acc:.4f} ({correct}/{total})")

# ==================== 保存结果 ====================
results = {
    'true_labels': all_true,
    'pred_labels': all_pred,
    'confidences': all_conf,
    'test_accuracy': acc,
    'test_size': total
}
with open(os.path.join(OUTPUT_DIR, "test_predictions.pkl"), "wb") as f:
    pickle.dump(results, f)

with open(os.path.join(OUTPUT_DIR, "test_accuracy.txt"), "w") as f:
    f.write(f"EfficientNet-B0 测试集准确率: {acc:.4f} ({correct}/{total})\n")
    f.write(f"测试集大小: {total} 张 (前 {TEST_SIZE} 张，与 ResNet 测试范围一致)")

print(f"📁 结果保存至: {OUTPUT_DIR}")
print("=" * 60)
print("🎉 测试完成！请运行 evaluate_efficientnet.py 进行详细评估。")