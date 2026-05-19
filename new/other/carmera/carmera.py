import cv2
import os
import time

# ===================== 【可修改参数】 =====================
CAPTURE_INTERVAL = 0.3    # 拍照间隔（秒）
IMAGE_WIDTH = 640         # 图片宽度（固定640）
IMAGE_HEIGHT = 480        # 图片高度（固定480）
SAVE_FOLDER = "yolov5_train_images"  # 图片保存文件夹名
# ==========================================================

# 创建保存图片的文件夹（不存在则自动创建）
if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

# 初始化电脑摄像头（0=默认摄像头）
cap = cv2.VideoCapture(0)

# 强制设置摄像头分辨率（确保640*480，双重保险）
cap.set(cv2.CAP_PROP_FRAME_WIDTH, IMAGE_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, IMAGE_HEIGHT)

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("错误：无法打开摄像头！")
    exit()

# 图片计数（自动编号，避免覆盖）
img_count = 0
print(f"✅ 开始拍摄！每{CAPTURE_INTERVAL}秒拍一张，按【q】键停止...")
print(f"📂 图片保存路径：{os.path.abspath(SAVE_FOLDER)}")

# 主循环：实时显示画面 + 自动拍照
while True:
    # 读取摄像头一帧画面
    ret, frame = cap.read()
    if not ret:
        print("错误：无法读取摄像头画面！")
        break

    # 显示实时摄像头画面
    cv2.imshow("Camera Capture (Press q to quit)", frame)

    # 自动保存图片（每0.3秒执行一次）
    img_name = f"{SAVE_FOLDER}/img_{img_count:04d}.jpg"  # 命名：img_0000.jpg、img_0001.jpg...
    cv2.imwrite(img_name, frame)
    print(f"已保存：{img_name}")
    img_count += 1

    # 等待0.3秒 + 检测按键（q键退出）
    # cv2.waitKey(毫秒) 刚好实现0.3秒延时，比time.sleep更稳定
    if cv2.waitKey(int(CAPTURE_INTERVAL * 1000)) & 0xFF == ord('q'):
        break

# 释放摄像头资源 + 关闭窗口
cap.release()
cv2.destroyAllWindows()
print(f"\n✅ 拍摄结束！共保存了 {img_count} 张图片")