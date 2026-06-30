import os
import pickle
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HIST_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "tensorflow", "efficientnet_b0", "history.pkl")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("📈 绘制 EfficientNet-B0 训练曲线")
print("=" * 60)

with open(HIST_PATH, "rb") as f:
    hist = pickle.load(f)

epochs = range(1, len(hist['train_loss'])+1)
print(f"✅ 加载了 {len(epochs)} 轮训练记录")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs, hist['train_loss'], 'b-o', label='训练损失')
plt.plot(epochs, hist['val_loss'], 'r-s', label='验证损失')
plt.xlabel('训练轮次 (Epoch)')
plt.ylabel('损失值 (Loss)')
plt.title('EfficientNet-B0 损失曲线')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, hist['train_acc'], 'b-o', label='训练准确率')
plt.plot(epochs, hist['val_acc'], 'r-s', label='验证准确率')
plt.xlabel('训练轮次 (Epoch)')
plt.ylabel('准确率 (Accuracy)')
plt.title('EfficientNet-B0 准确率曲线')
plt.legend()
plt.grid(True)

plt.tight_layout()
save_path = os.path.join(OUT_DIR, 'efficientnet_curves.png')
plt.savefig(save_path, dpi=200)
print(f"✅ 曲线图已保存: {save_path}")
plt.show()
print("=" * 60)