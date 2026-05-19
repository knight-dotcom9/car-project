import cv2
import os
import numpy as np
import random

# ===================== 路径配置（和你项目完全匹配） =====================
# 原始图片路径
RAW_IMG_DIR = "../data/images"
# HSV二值图路径
HSV_IMG_DIR = "../data/hsv_img"
# 【增强后的图片】保存路径（训练用这个！）
AUG_IMG_DIR = "../data/aug_img"
# 你的标签文件（create_data生成的）
CSV_PATH = "../data/dataset.csv"
# 飞桨需要的list文件
TRAIN_LIST = "../data/train.list"
TEST_LIST = "../data/test.list"

# 自动创建文件夹
os.makedirs(RAW_IMG_DIR, exist_ok=True)
os.makedirs(HSV_IMG_DIR, exist_ok=True)
os.makedirs(AUG_IMG_DIR, exist_ok=True)


# ===================== 1. 你的HSV车道线提取 =====================
def lane_hsv():
    print("正在提取车道线二值图...")
    lower_hsv = np.array([0, 63, 149])
    upper_hsv = np.array([89, 255, 255])

    for img_name in os.listdir(RAW_IMG_DIR):
        if img_name.lower().endswith(('jpg', 'png', 'jpeg')):
            src = cv2.imread(os.path.join(RAW_IMG_DIR, img_name))
            hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
            cv2.imwrite(os.path.join(HSV_IMG_DIR, img_name), mask)
    print("✅ 二值图提取完成！")


# ===================== 2. 数据增强（保存到硬盘，飞桨用） =====================
def add_black_bg_noise(img):
    h, w = img.shape
    black_pixels = np.where(img == 0)
    total_black = len(black_pixels[0])
    if total_black == 0:
        return img
    noise_ratio = random.uniform(0.01, 0.02)
    noise_num = int(total_black * noise_ratio)
    idx = np.random.choice(total_black, noise_num, replace=False)
    y, x = black_pixels[0][idx], black_pixels[1][idx]
    img[y, x] = 255
    return img


def random_morph(img):
    kernel = np.ones((2, 2), np.uint8)
    if random.random() > 0.5:
        return cv2.dilate(img, kernel, iterations=1)
    else:
        return cv2.erode(img, kernel, iterations=1)


def generate_aug_images():
    print("正在生成增强图片（黑底噪点+形态学）...")
    for img_name in os.listdir(HSV_IMG_DIR):
        if img_name.lower().endswith(('jpg', 'png')):
            img = cv2.imread(os.path.join(HSV_IMG_DIR, img_name), 0)
            # 执行2种增强
            img = add_black_bg_noise(img)
            img = random_morph(img)
            # 保存增强图
            cv2.imwrite(os.path.join(AUG_IMG_DIR, img_name), img)
    print("✅ 增强图片保存至：../data/aug_img")


# ===================== 3. 生成飞桨需要的 train.list / test.list =====================
def generate_paddle_list():
    print("正在生成飞桨训练用 list 文件...")

    # 读取标签（简单读取csv，不用pandas）
    lines = []
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        next(f)  # 跳过表头
        for line in f:
            filename, steer, throttle = line.strip().split(',')
            lines.append(f"aug_img/{filename} {steer}")

    # 打乱数据
    random.shuffle(lines)
    # 8:2拆分
    split = int(len(lines) * 0.8)
    train_lines = lines[:split]
    test_lines = lines[split:]

    # 写入list
    with open(TRAIN_LIST, 'w') as f:
        f.write('\n'.join(train_lines))
    with open(TEST_LIST, 'w') as f:
        f.write('\n'.join(test_lines))

    print("✅ train.list / test.list 生成完成！")
    print(f"训练集：{len(train_lines)} 张")
    print(f"测试集：{len(test_lines)} 张")


# ===================== 一键执行 =====================
if __name__ == "__main__":
    lane_hsv()  # 1. 提取二值图
    generate_aug_images()  # 2. 生成增强图
    generate_paddle_list()  # 3. 生成飞桨list文件
    print("\n🎉 全部完成！直接运行你的训练代码即可！")