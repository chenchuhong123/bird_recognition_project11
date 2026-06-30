import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from collections import Counter

# ==================== 配置中文字体 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ★★★ 修复路径：当前脚本在 scripts/pytorch/ 下，需要向上两级到达项目根目录 ★★★
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "outputs", "pytorch", "test_predictions.pkl")
META_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 加载数据 ====================
print("📂 加载预测结果和类别映射...")
with open(PREDICTIONS_PATH, "rb") as f:
    preds = pickle.load(f)

with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

true_labels = preds['true_labels']      # 0~1010
pred_labels = preds['pred_labels']      # 0~1010
confidences = preds['confidences']
test_acc = preds['test_accuracy']

id_to_classname = meta['id_to_classname']  # 原始 key 是 1~1011
# 构建 0~1010 到类别名的映射
sorted_items = sorted(id_to_classname.items(), key=lambda x: x[0])
class_names = [name for (cls_id, name) in sorted_items]

print(f"✅ 加载完成！测试集大小: {len(true_labels)}")
print(f"✅ 总类别数: {len(class_names)}")
print(f"✅ 测试集准确率: {test_acc:.4f}")

# ==================== 计算核心指标 ====================
print("\n📊 正在计算评估指标...")

accuracy = test_acc

precision_macro = precision_score(true_labels, pred_labels, average='macro', zero_division=0)
recall_macro = recall_score(true_labels, pred_labels, average='macro', zero_division=0)
f1_macro = f1_score(true_labels, pred_labels, average='macro', zero_division=0)

precision_weighted = precision_score(true_labels, pred_labels, average='weighted', zero_division=0)
recall_weighted = recall_score(true_labels, pred_labels, average='weighted', zero_division=0)
f1_weighted = f1_score(true_labels, pred_labels, average='weighted', zero_division=0)

print(f"  宏平均 (Macro) - 精确率: {precision_macro:.4f}, 召回率: {recall_macro:.4f}, F1: {f1_macro:.4f}")
print(f"  加权平均 (Weighted) - 精确率: {precision_weighted:.4f}, 召回率: {recall_weighted:.4f}, F1: {f1_weighted:.4f}")

# 计算各类别 F1
f1_per_class = []
for i in range(len(class_names)):
    tp = sum([1 for t, p in zip(true_labels, pred_labels) if t == i and p == i])
    fp = sum([1 for t, p in zip(true_labels, pred_labels) if t != i and p == i])
    fn = sum([1 for t, p in zip(true_labels, pred_labels) if t == i and p != i])
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    f1_per_class.append(f1)

f1_per_class = np.array(f1_per_class)
worst_10 = np.argsort(f1_per_class)[:10]
best_10 = np.argsort(f1_per_class)[-10:]

print("\n📉 F1 最低的 10 个类别（模型表现最差）:")
for idx in worst_10:
    print(f"  {class_names[idx]}: F1={f1_per_class[idx]:.3f}")

print("\n📈 F1 最高的 10 个类别（模型表现最好）:")
for idx in best_10:
    print(f"  {class_names[idx]}: F1={f1_per_class[idx]:.3f}")

# ==================== 绘制混淆矩阵（Top-20 混淆对）====================
print("\n🖼️ 正在生成混淆矩阵图...")
confusion_pairs = []
for t, p in zip(true_labels, pred_labels):
    if t != p:
        confusion_pairs.append((t, p))

pair_counts = Counter(confusion_pairs)
most_confused = pair_counts.most_common(20)

if most_confused:
    involved_classes = set()
    for (t, p), _ in most_confused:
        involved_classes.add(t)
        involved_classes.add(p)
    involved_classes = sorted(list(involved_classes))
    
    idx_map = {old: new for new, old in enumerate(involved_classes)}
    sub_confusion = np.zeros((len(involved_classes), len(involved_classes)), dtype=int)
    
    for (t, p), count in most_confused:
        sub_confusion[idx_map[t], idx_map[p]] = count
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(sub_confusion, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=[class_names[i] for i in involved_classes],
                yticklabels=[class_names[i] for i in involved_classes],
                cbar_kws={'label': '混淆次数'})
    plt.title('ResNet-50 最常混淆的 20 对鸟类类别', fontsize=16, fontweight='bold')
    plt.xlabel('预测类别', fontsize=14)
    plt.ylabel('真实类别', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    
    confusion_fig_path = os.path.join(OUTPUT_DIR, "resnet50_confusion.png")
    plt.savefig(confusion_fig_path, dpi=300, bbox_inches='tight')
    print(f"✅ 混淆矩阵已保存至: {confusion_fig_path}")
    plt.show()
else:
    print("⚠️ 没有发现错误分类的样本，模型完美！")

# ==================== 保存评估报告 ====================
metrics_summary = f"""
========== ResNet-50 评估报告 ==========

测试集大小: {len(true_labels)} 张图片
总类别数: {len(class_names)}

【总体指标】
  准确率 (Accuracy): {accuracy:.4f}
  宏平均精确率 (Macro Precision): {precision_macro:.4f}
  宏平均召回率 (Macro Recall): {recall_macro:.4f}
  宏平均F1 (Macro F1): {f1_macro:.4f}
  加权平均精确率 (Weighted Precision): {precision_weighted:.4f}
  加权平均召回率 (Weighted Recall): {recall_weighted:.4f}
  加权平均F1 (Weighted F1): {f1_weighted:.4f}

【F1 最低的 10 个类别】
"""
for idx in worst_10:
    metrics_summary += f"  {class_names[idx]}: F1={f1_per_class[idx]:.3f}\n"

metrics_summary += "\n【F1 最高的 10 个类别】\n"
for idx in best_10:
    metrics_summary += f"  {class_names[idx]}: F1={f1_per_class[idx]:.3f}\n"

print(metrics_summary)

report_path = os.path.join(OUTPUT_DIR, "resnet50_evaluation.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(metrics_summary)
print(f"📁 评估报告已保存至: {report_path}")

print("\n" + "="*50)
print("🎉 评估完成！")