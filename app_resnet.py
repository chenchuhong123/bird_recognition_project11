import os
import csv
import pickle
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import gradio as gr
import matplotlib.pyplot as plt

# -------------------------- 全局路径配置 --------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "checkpoints", "pytorch", "best_model.pth")
META_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "nabirds_meta.pkl")
EXPORT_CSV = os.path.join(PROJECT_ROOT, "outputs", "批量预测结果表格.csv")
VIS_SAVE_DIR = os.path.join(PROJECT_ROOT, "outputs", "预测可视化图片")
NUM_CLASSES = 1011
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(VIS_SAVE_DIR, exist_ok=True)
os.makedirs(os.path.dirname(EXPORT_CSV), exist_ok=True)

# 消除中文警告
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 60)
print("🦜 鸟类识别可视化系统 V4 启动")
print(f"推理设备: {DEVICE}")
print("=" * 60)

# -------------------------- 中英鸟类对照词典 --------------------------
bird_name_trans = {
    "Bald Eagle (Immature, juvenile)": "白头鹰（未成鸟）",
    "Bald Eagle (Adult, subadult)": "白头鹰（成鸟/亚成鸟）",
    "Swainson's Hawk (Dark morph)": "斯文森鹰（暗色型）",
    "Swainson's Hawk (Light morph)": "斯文森鹰（亮色型）",
    "Gray-crowned Rosy-Finch": "灰冠岭雀",
    "Bufflehead (Breeding male)": "巨头鹊鸭（繁殖雄鸟）",
    "Red-breasted Merganser (Breeding male)": "红胸秋沙鸭（繁殖雄鸟）",
    "Common Merganser (Breeding male)": "普通秋沙鸭（繁殖雄鸟）",
    "Surf Scoter (Male)": "斑头海番鸭（雄鸟）",
    "Pigeon Guillemot (Breeding)": "海鸽（繁殖期）",
    "Common Goldeneye (Breeding male)": "白枕鹊鸭（繁殖雄鸟）",
    "Common Eider (Adult male)": "欧绒鸭（成年雄鸟）",
    "Black-billed Magpie": "黑嘴喜鹊",
    "Long-tailed Duck (Winter male)": "长尾鸭（冬季雄鸟）",
    "Little Blue Heron (Adult)": "小蓝鹭（成鸟）",
    "American Robin": "美洲知更鸟",
    "Blue Jay": "蓝松鸦",
    "Northern Cardinal": "红衣主教鸟",
    "Downy Woodpecker": "绒啄木鸟",
    "Mourning Dove": "哀鸽",
    "House Sparrow": "家麻雀",
    "European Starling": "欧洲椋鸟",
    "Red-winged Blackbird": "红翅黑鹂",
    "Common Grackle": "普通拟八哥",
    "White-tailed Kite": "白尾鸢",
    "Clark's Grebe": "克氏䴙䴘",
    "Anhinga": "蛇鹈",
    "Black Oystercatcher": "黑蛎鹬",
    "Red-necked Grebe": "赤颈䴙䴘",
    "Palm Warbler": "棕榈林莺",
    "Scarlet Tanager": "猩红丽唐纳雀",
    "Lazuli Bunting": "白腹蓝彩鹀",
}

# -------------------------- 加载标签映射 --------------------------
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

id_to_classname_raw = meta["id_to_classname"]
id_to_label = meta["id_to_label"]
id_to_path = meta["id_to_path"]

sorted_ids = sorted(id_to_classname_raw.keys())
raw_id_to_idx = {raw_id: idx for idx, raw_id in enumerate(sorted_ids)}

cn_class_names = []
en_class_names = []
for raw_id in sorted_ids:
    en_name = id_to_classname_raw[raw_id]
    cn_name = bird_name_trans.get(en_name, en_name)
    cn_class_names.append(cn_name)
    en_class_names.append(en_name)

print(f"✅ 加载 {len(cn_class_names)} 种鸟类（部分已汉化）")

imgname_true_label = {}
for img_id, label in id_to_label.items():
    rel_path = id_to_path[img_id]
    filename = os.path.basename(rel_path)
    imgname_true_label[filename] = label

print(f"✅ 已加载 {len(imgname_true_label)} 张图片的标注信息")

# -------------------------- 加载ResNet50模型 --------------------------
model = models.resnet50(weights=None)
in_dim = model.fc.in_features
model.fc = nn.Linear(in_dim, NUM_CLASSES)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
best_acc = checkpoint.get("best_val_acc", 0.0)
print(f"✅ 模型加载完成，最佳验证准确率：{best_acc:.4f}")

# -------------------------- 图像预处理流水线 --------------------------
img_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# -------------------------- 绘制Top5柱状图 --------------------------
def draw_top5_bar(name_list, conf_list):
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#7209B7"]
    bar_values = [round(p * 100, 2) for p in conf_list]
    bars = ax.bar(name_list, bar_values, color=colors)
    ax.set_title("Top-5 预测鸟类置信度", fontsize=14)
    ax.set_ylabel("置信度 (%)")
    ax.tick_params(axis='x', rotation=20)
    ax.set_ylim(0, 105)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.2f}%", ha="center", fontsize=10)
    plt.tight_layout()
    save_path = os.path.join(VIS_SAVE_DIR, "单张前五置信度图.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path

# -------------------------- 单张识别（修复：不返回dict，返回纯文本，解决jinja2报错） --------------------------
def single_predict(pil_img):
    if pil_img is None:
        return "请上传图片", None

    tensor = img_transform(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(tensor)
        prob = torch.softmax(out, dim=1)
        top5_prob, top5_idx = torch.topk(prob, k=5)

    prob_list = top5_prob.squeeze().tolist()
    idx_list = top5_idx.squeeze().tolist()
    if isinstance(prob_list, float):
        prob_list = [prob_list]
        idx_list = [idx_list]

    text_result = "===== Top5 鸟类预测结果 =====\n"
    name_cn_list = []
    score_list = []
    for idx, p in zip(idx_list, prob_list):
        raw_label = sorted_ids[idx]
        en = id_to_classname_raw[raw_label]
        cn = cn_class_names[idx]
        score = round(p * 100, 2)
        text_result += f"{en} ({cn})  置信度：{score}%\n"
        name_cn_list.append(cn)
        score_list.append(p)

    bar_img_path = draw_top5_bar(name_cn_list, score_list)
    return text_result, bar_img_path

# -------------------------- 批量文件夹推理 --------------------------
def batch_predict(folder_path):
    try:
        if not folder_path or not os.path.isdir(folder_path):
            return "文件夹路径无效，请重新输入", [], None

        suffix = (".jpg", ".jpeg", ".png", ".bmp")
        img_paths = []
        for f in os.listdir(folder_path):
            if f.lower().endswith(suffix):
                img_paths.append(os.path.join(folder_path, f))

        if len(img_paths) == 0:
            return "文件夹内未找到图片", [], None

        batch_table = []
        vis_img_list = []
        correct_cnt = 0
        wrong_cnt = 0
        no_label_cnt = 0

        for full_p in img_paths:
            fname = os.path.basename(full_p)
            try:
                img = Image.open(full_p).convert("RGB")
                tensor = img_transform(img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    out = model(tensor)
                    prob = torch.softmax(out, dim=1)
                    top1_conf, top1_idx = torch.topk(prob, k=1)

                pred_idx = int(top1_idx.item())
                pred_raw_label = sorted_ids[pred_idx]
                pred_en = id_to_classname_raw[pred_raw_label]
                pred_cn = cn_class_names[pred_idx]
                pred_name = f"{pred_en} ({pred_cn})"
                pred_conf = round(top1_conf.item() * 100, 2)

                true_label = imgname_true_label.get(fname, None)

                if true_label is not None:
                    true_idx = raw_id_to_idx[true_label]
                    true_en = id_to_classname_raw[true_label]
                    true_cn = cn_class_names[true_idx]
                    true_name = f"{true_en} ({true_cn})"
                    is_correct = (pred_raw_label == true_label)
                    if is_correct:
                        correct_cnt += 1
                        text_color = "#009933"
                        status = "预测正确"
                    else:
                        wrong_cnt += 1
                        text_color = "#dd2222"
                        status = "预测错误"
                    row = [fname, true_name, pred_name, f"{pred_conf}%", status]
                else:
                    no_label_cnt += 1
                    text_color = "#444444"
                    status = "无标注"
                    row = [fname, "无标注信息", pred_name, f"{pred_conf}%", status]

                batch_table.append(row)

                fig, ax = plt.subplots(figsize=(6, 6))
                ax.imshow(img)
                ax.axis("off")
                title_text = f"{fname}\n预测: {pred_name}\n置信度: {pred_conf}%\n{status}"
                ax.set_title(title_text, color=text_color, fontsize=11)
                save_p = os.path.join(VIS_SAVE_DIR, f"vis_{fname}")
                plt.savefig(save_p, bbox_inches="tight", dpi=120)
                plt.close()
                vis_img_list.append(save_p)

            except Exception as e:
                batch_table.append([fname, "读取失败", str(e), "/", "异常"])
                no_label_cnt += 1

        with open(EXPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["图片文件名", "真实鸟类", "预测鸟类", "置信度", "判定结果"])
            w.writerows(batch_table)

        total = len(img_paths)
        summary = f"""批量推理完成！
        ├─ 总计: {total} 张
        ├─ 预测正确: {correct_cnt}
        ├─ 预测错误: {wrong_cnt}
        └─ 无标注/异常: {no_label_cnt}
        表格路径: {EXPORT_CSV}"""

        return summary, vis_img_list, EXPORT_CSV

    except Exception as total_err:
        return f"批量执行异常：{str(total_err)}", [], None

# -------------------------- UI界面（最简，无UploadButton、无File上传、无多余事件） --------------------------
demo = gr.Blocks(title="鸟类识别系统 V4")
with demo:
    gr.Markdown("""
    # 🦜 NABirds 1011类鸟类智能识别系统
    ### ResNet50 迁移学习 | 双标签页：单张识别 / 批量文件夹推理
    """)
    gr.Markdown("---")

    with gr.Tabs():
        with gr.TabItem("📸 单张图片识别"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_img = gr.Image(type="pil", height=400, label="拖拽或点击上传图片")
                    btn_single = gr.Button("开始识别", variant="primary")
                with gr.Column(scale=1):
                    text_out = gr.Textbox(label="Top-5 预测结果", lines=8)
                    bar_out = gr.Image(type="filepath", label="置信度柱状图", height=320)

        with gr.TabItem("📂 批量文件夹推理"):
            gr.Markdown("""
            ### 操作说明
            1. 手动粘贴本地图片文件夹完整路径
            2. 点击【开始批量推理】
            """)
            batch_folder_input = gr.Textbox(label="文件夹路径", placeholder="示例：C:\\Users\\陈cc\\Desktop\\test2")
            btn_batch = gr.Button("开始批量推理", variant="primary")
            batch_summary = gr.Textbox(label="批量统计", interactive=False, lines=6)
            batch_gallery = gr.Gallery(label="预览图（绿=正确 / 红=错误）", columns=4, height=500)
            csv_download = gr.File(label="下载 CSV 表格")

    gr.Markdown("""
    ---
    提示：置信度0~100%，数值越高模型预测越可信。
    """)

    # 仅保留两个按钮点击事件，无任何上传组件
    btn_single.click(fn=single_predict, inputs=[input_img], outputs=[text_out, bar_out])
    btn_batch.click(fn=batch_predict, inputs=[batch_folder_input], outputs=[batch_summary, batch_gallery, csv_download])

# -------------------------- 启动（无theme参数，最简启动） --------------------------
if __name__ == "__main__":
    print("\n网页地址：http://127.0.0.1:7860")
    demo.launch(server_name="127.0.0.1", share=False)