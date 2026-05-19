import cv2
import numpy as np
import os
import random

# ====================== 智能车专用：仅黑色背景加噪点 ======================
INPUT_DIR = "input"
OUTPUT_DIR = "output"
NOISE_RATIO = 0.02  # 噪点强度：0.01轻  0.02推荐  0.03重
# =======================================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


def auto_car_image_enhance(img):
    # 核心：只在黑色区域(0)加白色噪点(255)，白色车道(255)完全不动
    h, w = img.shape

    # 获取所有黑色背景的像素坐标
    black_pixels = np.where(img == 0)
    total_black = len(black_pixels[0])

    # 计算要添加的噪点数量
    noise_num = int(total_black * NOISE_RATIO)

    if noise_num > 0:
        # 随机选择黑色像素，改为白色噪点
        idx = np.random.choice(total_black, noise_num, replace=False)
        y = black_pixels[0][idx]
        x = black_pixels[1][idx]
        img[y, x] = 255  # 仅黑底加白点

    return img


# 批量处理（无任何跳过、无任何过滤）
for filename in os.listdir(INPUT_DIR):
    # 读取为灰度二值图
    img = cv2.imread(os.path.join(INPUT_DIR, filename), 0)
    # 执行增强
    enhanced_img = auto_car_image_enhance(img)
    # 保存图片
    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), enhanced_img)
    print(f"已处理：{filename}")

print("✅ 处理完成：仅黑色背景加噪点，白色车道无噪点！")