import pickle
import os
import random
import shutil

# 加载元数据
meta_path = os.path.join("data", "processed", "nabirds_meta.pkl")
with open(meta_path, "rb") as f:
    meta = pickle.load(f)

# 打印pkl内部所有字段
print("pkl文件内所有键：", list(meta.keys()))

id_to_path = meta["id_to_path"]
# 取出全部图片ID
all_img_ids = list(id_to_path.keys())

# 随机抽取10张
chosen = random.sample(all_img_ids, 10)

# 目标文件夹
target_folder = r"C:\Users\陈cc\Desktop\demo_images"
os.makedirs(target_folder, exist_ok=True)

for img_id in chosen:
    rel_path = id_to_path[img_id]
    src = os.path.join("data", "raw", "nabirds", "images", rel_path)
    file_name = os.path.basename(rel_path)
    dst = os.path.join(target_folder, file_name)
    shutil.copy(src, dst)
    print(f"复制完成：{dst}")

print("\n10张图片全部提取完毕，保存在桌面demo_images文件夹")