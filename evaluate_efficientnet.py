import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from collections import Counter

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRED_PATH = os.path.join(PROJECT_ROOT, "outputs", "tensorflow", "efficientnet_b0", "test_predictions.pkl")
META_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("📊 EfficientNet-B0 评估开始")
print("=" * 60)

# 加载预测结果与元数据
with open(PRED_PATH, "rb") as f:
    preds = pickle.load(f)
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

true = preds['true_labels']
pred = preds['pred_labels']
acc = preds['test_accuracy']

# 修复：id_to_classname key是1~1011，索引i(0~1010)对应key=i+1，只取存在的键
id_to_name = meta['id_to_classname']
# 安全生成类别名，避免访问不存在的key
class_names = []
for raw_id in range(1, 1012):
    if raw_id in id_to_name:
        class_names.append(id_to_name[raw_id])
    else:
        class_names.append(f"未知类别{raw_id}")

print(f"✅ 测试集大小: {len(true)} 张")
print(f"✅ 准确率: {acc:.4f}")

# ==================== 混淆矩阵（取前20个最常混淆的对）====================
pairs = [(t, p) for t, p in zip(true, pred) if t != p]
most_common = Counter(pairs).most_common(20)

if most_common:
    classes = set()
    for (t, p), _ in most_common:
        classes.add(t); classes.add(p)
    classes = sorted(classes)
    idx_map = {v: i for i, v in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for (t, p), cnt in most_common:
        cm[idx_map[t], idx_map[p]] = cnt

    plt.figure(figsize=(14, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[class_names[i] for i in classes],
                yticklabels=[class_names[i] for i in classes])
    plt.title('EfficientNet-B0 混淆矩阵 (Top-20 混淆对)', fontsize=14)
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'efficientnet_confusion.png'), dpi=200)
    print(f"✅ 混淆矩阵已保存: {os.path.join(OUT_DIR, 'efficientnet_confusion.png')}")
    plt.show()
else:
    print("✅ 没有错误分类，模型完美！")

# ==================== 保存评估报告 ====================
# 只展示前10类，防止过长
show_num = min(10, len(class_names))
report = classification_report(
    true, pred,
    labels=list(range(show_num)),
    target_names=[class_names[i] for i in range(show_num)],
    zero_division=0
)

with open(os.path.join(OUT_DIR, 'efficientnet_evaluation.txt'), 'w', encoding='utf-8') as f:
    f.write("=" * 50 + "\n")
    f.write("EfficientNet-B0 评估报告\n")
    f.write(f"测试集大小: {len(true)} 张\n")
    f.write(f"准确率 (Accuracy): {acc:.4f}\n")
    f.write("=" * 50 + "\n\n")
    f.write(report)

print(f"✅ 评估报告已保存: {os.path.join(OUT_DIR, 'efficientnet_evaluation.txt')}")
print("=" * 60)
print("🎉 评估完成！")