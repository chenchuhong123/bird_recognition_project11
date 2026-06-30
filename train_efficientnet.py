import os
import pickle
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import random

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "nabirds")
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "tensorflow", "efficientnet_b0")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 16                    # 保持和你之前的5轮测试一致
TOTAL_EPOCHS = 35                  # 总轮数（包含已训练的5轮）
NUM_CLASSES = 1011
IMG_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

print("=" * 60)
print("🚀 TensorFlow + EfficientNet-B0 训练（续跑模式）")
print(f"   设备: {'GPU' if tf.config.list_physical_devices('GPU') else 'CPU'}")
print(f"   批次: {BATCH_SIZE}, 总轮数: {TOTAL_EPOCHS}")
print("=" * 60)

# ==================== 加载元数据 ====================
with open(PROCESSED_PATH, "rb") as f:
    meta = pickle.load(f)

id_to_path = meta['id_to_path']
id_to_label = meta['id_to_label']
train_ids = meta['train_ids']

random.seed(42)
random.shuffle(train_ids)
split_idx = int(len(train_ids) * 0.9)
train_ids_sub = train_ids[:split_idx]
val_ids = train_ids[split_idx:]

print(f"✅ 训练集: {len(train_ids_sub)} 张")
print(f"✅ 验证集: {len(val_ids)} 张")

# ==================== 数据预处理 ====================
def load_and_preprocess(img_id, is_training=True):
    full_path = os.path.join(DATA_DIR, "images", id_to_path[img_id])
    img = load_img(full_path)
    img_array = img_to_array(img).astype(np.float32)
    
    if is_training:
        h, w = img_array.shape[0], img_array.shape[1]
        scale = np.random.uniform(0.08, 1.0)
        aspect = np.random.uniform(3/4, 4/3)
        crop_h = int(h * scale)
        crop_w = int(crop_h / aspect)
        if crop_w > w:
            crop_w = w
            crop_h = int(crop_w * aspect)
        top = np.random.randint(0, max(1, h - crop_h + 1))
        left = np.random.randint(0, max(1, w - crop_w + 1))
        img_cropped = img_array[top:top+crop_h, left:left+crop_w]
        img_resized = tf.image.resize(img_cropped, (IMG_SIZE, IMG_SIZE)).numpy()
        if np.random.random() > 0.5:
            img_resized = np.fliplr(img_resized).copy()
    else:
        img_resized = tf.image.resize(img_array, (256, 256)).numpy()
        h, w = 224, 224
        top = (256 - h) // 2
        left = (256 - w) // 2
        img_resized = img_resized[top:top+h, left:left+w]
    
    img_normalized = (img_resized / 255.0 - MEAN) / STD
    label = id_to_label[img_id] - 1
    return img_normalized.astype(np.float32), label

def create_dataset(img_ids, batch_size, is_training=True):
    def gen():
        for img_id in img_ids:
            img, label = load_and_preprocess(img_id, is_training)
            yield img, label
    dataset = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32)
        )
    )
    if is_training:
        dataset = dataset.shuffle(2000)
    
    # ★★★ 修复：添加 .repeat() 确保数据无限循环 ★★★
    dataset = dataset.repeat()
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

train_dataset = create_dataset(train_ids_sub, BATCH_SIZE, is_training=True)
val_dataset = create_dataset(val_ids, BATCH_SIZE, is_training=False)

# ==================== 续跑核心逻辑 ====================
model_path = os.path.join(CHECKPOINT_DIR, "best_model.h5")
history_path = os.path.join(CHECKPOINT_DIR, "history.pkl")

initial_epoch = 0
old_history = None

# 检测是否存在已有模型和历史
if os.path.exists(model_path) and os.path.exists(history_path):
    print("📂 检测到已有模型和历史记录，尝试续跑...")
    with open(history_path, "rb") as f:
        old_history = pickle.load(f)
    
    old_keys = list(old_history.keys())
    print(f"   旧历史记录中的键: {old_keys}")
    
    trained_epochs = len(old_history[old_keys[0]])
    if trained_epochs >= TOTAL_EPOCHS:
        print(f"⚠️ 已有轮数 ({trained_epochs}) 已达到目标轮数 ({TOTAL_EPOCHS})，无需继续训练。")
        exit(0)
    initial_epoch = trained_epochs
    print(f"✅ 已训练 {initial_epoch} 轮，将从第 {initial_epoch+1} 轮继续训练至 {TOTAL_EPOCHS} 轮。")
    
    model = tf.keras.models.load_model(model_path)
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
else:
    print("📂 未检测到已有模型，从头开始训练...")
    base_model = EfficientNetB0(weights='imagenet', include_top=False,
                                input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling='avg')
    base_model.trainable = False
    model = models.Sequential([
        base_model,
        layers.Dropout(0.2),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

model.summary()

# ==================== 训练 ====================
print(f"\n🚀 开始续跑训练（从第 {initial_epoch+1} 轮到第 {TOTAL_EPOCHS} 轮）...")
start = time.time()

history = model.fit(
    train_dataset,
    epochs=TOTAL_EPOCHS,
    initial_epoch=initial_epoch,
    validation_data=val_dataset,
    steps_per_epoch=len(train_ids_sub) // BATCH_SIZE,
    validation_steps=len(val_ids) // BATCH_SIZE,
    verbose=1
)

print(f"✅ 训练完成！耗时: {time.time()-start:.2f} 秒")

# ==================== 合并并保存完整历史 ====================
new_history = history.history
print(f"   新历史记录中的键: {list(new_history.keys())}")

if old_history is not None:
    old_keys = list(old_history.keys())
    key_mapping = {
        'loss': 'train_loss',
        'accuracy': 'train_acc',
        'val_loss': 'val_loss',
        'val_accuracy': 'val_acc'
    }
    if 'train_loss' in old_keys:
        mapped_new_history = {}
        for new_key, old_key in key_mapping.items():
            if new_key in new_history:
                mapped_new_history[old_key] = new_history[new_key]
        new_history = mapped_new_history
    
    merged_history = {}
    for key in old_keys:
        if key in new_history:
            merged_history[key] = old_history[key] + new_history[key]
        else:
            merged_history[key] = old_history[key]
else:
    merged_history = new_history

with open(history_path, "wb") as f:
    pickle.dump(merged_history, f)
print(f"📁 完整历史（共 {len(merged_history[list(merged_history.keys())[0]])} 轮）已保存至 {history_path}")

model.save(model_path)
print(f"📁 最终模型已保存至 {model_path}")

print("=" * 60)
print("🎉 续跑训练完成！")