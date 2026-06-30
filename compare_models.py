import os
import pickle
import re
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ==================== 读取 ResNet-50 准确率（从测试结果文件读取）====================
resnet_pred_path = os.path.join(PROJECT_ROOT, "outputs", "pytorch", "test_predictions.pkl")
if os.path.exists(resnet_pred_path):
    with open(resnet_pred_path, "rb") as f:
        resnet_preds = pickle.load(f)
    resnet_acc = resnet_preds['test_accuracy']
    print(f"✅ ResNet-50 准确率: {resnet_acc:.4f} ({resnet_acc*100:.2f}%)")
else:
    print(f"⚠️ 未找到 {resnet_pred_path}，使用默认值")
    resnet_acc = 0.1714

# ==================== 读取 EfficientNet-B0 准确率 ====================
eff_path = os.path.join(PROJECT_ROOT, "outputs", "tensorflow", "efficientnet_b0", "test_predictions.pkl")
if os.path.exists(eff_path):
    with open(eff_path, "rb") as f:
        eff_preds = pickle.load(f)
    eff_acc = eff_preds['test_accuracy']
    print(f"✅ EfficientNet-B0 准确率: {eff_acc:.4f} ({eff_acc*100:.2f}%)")
else:
    print(f"⚠️ 未找到 {eff_path}，尝试读取 txt 文件...")
    eff_txt_path = os.path.join(PROJECT_ROOT, "outputs", "tensorflow", "efficientnet_b0", "test_accuracy.txt")
    if os.path.exists(eff_txt_path):
        with open(eff_txt_path, "r") as f:
            content = f.read()
            match = re.search(r"准确率: (\d+\.\d+)", content)
            if match:
                eff_acc = float(match.group(1))
            else:
                eff_acc = 0.0
    else:
        eff_acc = 0.0

print(f"\n📊 最终对比数据:")
print(f"   ResNet-50:      {resnet_acc*100:.2f}%")
print(f"   EfficientNet-B0: {eff_acc*100:.2f}%")

# ==================== 绘制对比柱状图 ====================
models = ['ResNet-50\n(PyTorch)', 'EfficientNet-B0\n(TensorFlow)']
accuracies = [resnet_acc, eff_acc]
colors = ['#3498db', '#2ecc71']

plt.figure(figsize=(8, 6))
bars = plt.bar(models, accuracies, color=colors, edgecolor='black', linewidth=1.5)

for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
             f'{acc:.2%}', ha='center', va='bottom', fontsize=14, fontweight='bold')

plt.ylabel('测试集准确率 (Top-1)', fontsize=14)
plt.title('ResNet-50 vs EfficientNet-B0 准确率对比\n(NABirds 数据集, 1011 类, 相同测试集 5000 张)', fontsize=12)
plt.ylim(0, max(accuracies) + 0.08)
plt.grid(axis='y', linestyle='--', alpha=0.3)

plt.text(0, 0.02, '参数量: 25M', ha='center', fontsize=10)
plt.text(1, 0.02, '参数量: 5.3M', ha='center', fontsize=10)

plt.tight_layout()
save_path = os.path.join(OUT_DIR, 'model_comparison.png')
plt.savefig(save_path, dpi=200)
print(f"\n✅ 对比图已保存: {save_path}")
plt.show()
print("=" * 60)
print("🎉 对比分析完成！")