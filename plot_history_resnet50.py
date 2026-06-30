import os
import pickle
import matplotlib.pyplot as plt

# ==================== 配置中文字体 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ★★★ 修复：当前脚本在 scripts/pytorch/ 下，向上两级到达项目根目录 ★★★
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HISTORY_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "pytorch", "history.pkl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 加载训练历史 ====================
print("📂 加载训练历史...")
with open(HISTORY_PATH, "rb") as f:
    history = pickle.load(f)

train_loss = history['train_loss']
val_loss = history['val_loss']
train_acc = history['train_acc']
val_acc = history['val_acc']

# 实际轮数从第1轮开始
epochs = range(1, len(train_loss) + 1)
print(f"✅ 加载了 {len(train_loss)} 轮训练记录 (第 1 轮 ~ 第 {epochs[-1]} 轮)")

# ==================== 绘制 Loss 和 Accuracy 曲线 ====================
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, 'b-o', label='训练损失', linewidth=2, markersize=4)
plt.plot(epochs, val_loss, 'r-s', label='验证损失', linewidth=2, markersize=4)
plt.xlabel('训练轮次 (Epoch)', fontsize=12)
plt.ylabel('损失值 (Loss)', fontsize=12)
plt.title('ResNet-50 训练与验证损失曲线', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc, 'b-o', label='训练准确率', linewidth=2, markersize=4)
plt.plot(epochs, val_acc, 'r-s', label='验证准确率', linewidth=2, markersize=4)
plt.xlabel('训练轮次 (Epoch)', fontsize=12)
plt.ylabel('准确率 (Accuracy)', fontsize=12)
plt.title('ResNet-50 训练与验证准确率曲线', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "resnet50_curves.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 训练曲线图已保存至: {save_path}")
plt.show()

print("=" * 50)
print("🎉 图表生成完毕！")