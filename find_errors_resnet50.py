import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# ==================== 配置中文字体 ====================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ★★★ 修复：当前脚本在 scripts/pytorch/ 下，向上两级到达项目根目录 ★★★
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "nabirds")
PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "outputs", "pytorch", "test_predictions.pkl")
META_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures", "error_cases")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 加载数据 ====================
print("📂 加载预测结果和元数据...")
with open(PREDICTIONS_PATH, "rb") as f:
    preds = pickle.load(f)

with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

img_ids = preds['img_ids']
true_labels = preds['true_labels']
pred_labels = preds['pred_labels']
confidences = preds['confidences']

id_to_path = meta['id_to_path']
id_to_label = meta['id_to_label']
id_to_classname = meta['id_to_classname']

# 构建类别名映射 0~1010 -> 名称
sorted_class_items = sorted(id_to_classname.items(), key=lambda x: x[0])
class_names = [name for cls_num, name in sorted_class_items]

print(f"✅ 加载完成！测试集大小: {len(img_ids)}")

# ==================== 找出错误分类样本 ====================
errors = []
for i, (true, pred, conf, img_id) in enumerate(zip(true_labels, pred_labels, confidences, img_ids)):
    if true != pred:
        errors.append({
            'index': i,
            'img_id': img_id,
            'true_label': true,
            'pred_label': pred,
            'confidence': conf,
            'true_name': class_names[true],
            'pred_name': class_names[pred]
        })

print(f"✅ 总错误样本数: {len(errors)}")

if len(errors) == 0:
    print("🎉 模型没有犯任何错误！完美！")
    exit()

# 按置信度从高到低排序（找出"最有信心但错了"的样本）
errors_sorted = sorted(errors, key=lambda x: x['confidence'], reverse=True)

# 取前 20 个
top_errors = errors_sorted[:20]

print(f"📌 展示置信度最高的 {len(top_errors)} 个错误分类样本")

# ==================== 生成组合图 ====================
fig, axes = plt.subplots(4, 5, figsize=(20, 16))  # 4行5列，共20张
axes = axes.flatten()

for i, error in enumerate(top_errors):
    img_id = error['img_id']
    rel_path = id_to_path[img_id]
    full_path = os.path.join(DATA_DIR, "images", rel_path)
    
    # 读取图片
    img = Image.open(full_path).convert("RGB")
    
    # 显示图片
    axes[i].imshow(img)
    
    # 构建标题：真实类别 vs 预测类别（置信度）
    title = f"真实: {error['true_name'][:20]}\n预测: {error['pred_name'][:20]}\n置信度: {error['confidence']:.2%}"
    axes[i].set_title(title, fontsize=8, color='red')
    axes[i].axis('off')

# 如果错误样本不足20个，隐藏多余的子图
for j in range(len(top_errors), 20):
    axes[j].axis('off')

plt.suptitle('ResNet-50 Top-20 错误分类案例（模型最有信心但预测错误）', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout()
plt.subplots_adjust(top=0.93)

# 保存组合图
save_path = os.path.join(OUTPUT_DIR, "resnet50_error_cases.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
print(f"✅ 错误案例组合图已保存至: {save_path}")
plt.show()

# ==================== 同时保存单个错误案例（可选）====================
print("\n📁 正在保存单个错误案例图片...")
for i, error in enumerate(top_errors):
    img_id = error['img_id']
    rel_path = id_to_path[img_id]
    full_path = os.path.join(DATA_DIR, "images", rel_path)
    
    img = Image.open(full_path).convert("RGB")
    
    # 在图片上添加文字标注
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("simhei.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    text = f"真实: {error['true_name'][:15]}\n预测: {error['pred_name'][:15]}\n置信度: {error['confidence']:.2%}"
    draw.text((10, 10), text, fill=(255, 0, 0), font=font)
    
    # 保存
    save_single_path = os.path.join(OUTPUT_DIR, f"resnet50_error_{i+1:02d}.png")
    img.save(save_single_path)
    print(f"  ✅ 已保存: resnet50_error_{i+1:02d}.png")

print("\n" + "="*50)
print("🎉 错误案例提取完成！")