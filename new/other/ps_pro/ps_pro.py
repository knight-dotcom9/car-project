import cv2
import numpy as np
import os
import random
import shutil

# ====================== 配置参数（刚起步不用改） ======================
INPUT_IMG_DIR = "input_img"  # 【必须】放原始二值图
INPUT_LABEL_DIR = "input_label"  # 【必须】放原始同名txt标签
OUTPUT_IMG_DIR = "output_img"  # 增强图自动生成在这里
OUTPUT_LABEL_DIR = "output_label"  # 增强图的标签自动生成在这里
ENHANCE_PER_IMG_RANGE = (2, 3)  # 1张原图生成2-3张增强图
NOISE_RATIO_RANGE = (0.01, 0.02)  # 黑背景白点噪点比例
MORPH_KERNEL_SIZE = (2, 2)  # 形态学变换核大小
MORPH_ITERATIONS = 1  # 形态学变换迭代次数
# =====================================================================

# 创建输出文件夹
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)


# 1. 仅黑背景加白色噪点
def add_black_bg_white_noise(img):
    h, w = img.shape
    black_pixels = np.where(img == 0)
    total_black = len(black_pixels[0])
    if total_black == 0:
        return img
    noise_ratio = random.uniform(*NOISE_RATIO_RANGE)
    noise_num = int(total_black * noise_ratio)
    idx = np.random.choice(total_black, noise_num, replace=False)
    y, x = black_pixels[0][idx], black_pixels[1][idx]
    img[y, x] = 255
    return img


# 2. 轻微形态学变换
def random_morph_transform(img):
    kernel = np.ones(MORPH_KERNEL_SIZE, np.uint8)
    if random.random() > 0.5:
        img = cv2.dilate(img, kernel, iterations=MORPH_ITERATIONS)
    else:
        img = cv2.erode(img, kernel, iterations=MORPH_ITERATIONS)
    return img


# 单张图片增强流程
def enhance_single_image(img):
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    img = add_black_bg_white_noise(img)
    img = random_morph_transform(img)
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return img


# ====================== 主程序：成对生成增强图+标签 ======================
original_count = 0
enhanced_count = 0

for img_filename in os.listdir(INPUT_IMG_DIR):
    # 只处理图片文件
    if not img_filename.lower().endswith(('jpg', 'jpeg', 'png', 'bmp')):
        continue

    # 1. 读取原图
    img_path = os.path.join(INPUT_IMG_DIR, img_filename)
    img = cv2.imread(img_path, 0)
    if img is None:
        print(f"无法读取图片：{img_filename}，跳过")
        continue

    # 2. 读取对应的同名txt标签
    label_name = os.path.splitext(img_filename)[0] + ".txt"
    label_path = os.path.join(INPUT_LABEL_DIR, label_name)
    if not os.path.exists(label_path):
        print(f"找不到对应标签：{label_name}，跳过")
        continue

    original_count += 1

    # 3. 随机生成2-3张增强图 + 对应标签
    enhance_times = random.randint(*ENHANCE_PER_IMG_RANGE)
    for i in range(enhance_times):
        # 生成增强图
        enhanced_img = enhance_single_image(img.copy())
        # 生成增强图文件名
        enhanced_img_name = f"{os.path.splitext(img_filename)[0]}_enhance_{i + 1}{os.path.splitext(img_filename)[1]}"
        enhanced_img_path = os.path.join(OUTPUT_IMG_DIR, enhanced_img_name)
        # 保存增强图
        cv2.imwrite(enhanced_img_path, enhanced_img)

        # 【关键】同步生成增强图的标签：直接复制原图的标签
        enhanced_label_name = f"{os.path.splitext(img_filename)[0]}_enhance_{i + 1}.txt"
        enhanced_label_path = os.path.join(OUTPUT_LABEL_DIR, enhanced_label_name)
        shutil.copy(label_path, enhanced_label_path)

        enhanced_count += 1
        print(f"已生成：{enhanced_img_name} + {enhanced_label_name}")

# ====================== 最后校验匹配性 ======================
output_img_count = len([f for f in os.listdir(OUTPUT_IMG_DIR) if f.lower().endswith(('jpg', 'png'))])
output_label_count = len(os.listdir(OUTPUT_LABEL_DIR))

print("\n" + "=" * 60)
print(f"✅ 处理完成！")
print(f"原始有效配对：{original_count} 组")
print(f"生成增强配对：{enhanced_count} 组")
print(f"增强图数量：{output_img_count} 张")
print(f"增强标签数量：{output_label_count} 个")
if output_img_count == output_label_count:
    print(f"✅ 校验通过：增强图和标签完全匹配！")
else:
    print(f"❌ 校验失败：增强图和标签数量不一致，请检查！")
print("=" * 60)