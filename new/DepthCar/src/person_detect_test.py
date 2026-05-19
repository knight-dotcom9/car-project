"""
小人识别独立验证程序
功能：用 YOLOv5 检测小人，实时显示结果，追踪状态变化
用法：python person_detect_test.py
按 q 退出
"""
import sys
import os

# 确保能找到 models/ 和 utils/ 模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
import torch
import time
from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression
from utils.torch_utils import select_device

# ==================== 配置参数 ====================
# 模型路径（优先用 COCO 预训练模型测试小人，确认效果后再训练自己的模型）
MODEL_PATH = "../model/yolov5_model/best.pt"           # 现有的标志检测模型（8类）
COCO_MODEL_PATH = "../../yolov5/weights/yolov5s.pt"     # COCO 预训练模型（80类，person=0）

USE_COCO = True   # True=用COCO模型测试, False=用自训模型
CONF_THRESH = 0.40       # 置信度阈值（COCO识别玩具可能偏低，先设0.4）
IOU_THRESH = 0.45        # NMS IOU 阈值
IMG_SIZE = 320           # 推理尺寸
CAMERA_ID = 0            # 电脑摄像头=0，树莓派sign摄像头=/dev/cam_sign
PERSON_CLASS = "person"  # 要检测的类别名
AREA_THRESH = 200        # 最小检测框面积（过滤太小的误检）
DEBOUNCE_FRAMES = 5      # 连续多少帧没检测到才认为"小人已离开"

# ==================== 加载模型 ====================
device = select_device("cpu")
half = device.type != "cpu"

if USE_COCO:
    model_path = COCO_MODEL_PATH
else:
    model_path = MODEL_PATH

if not os.path.exists(model_path):
    print(f"错误：找不到模型文件 {model_path}")
    print(f"当前工作目录: {os.getcwd()}")
    sys.exit(1)

print(f"正在加载模型: {model_path}")
model = attempt_load(model_path, map_location=device)
names = model.module.names if hasattr(model, "module") else model.names
print(f"模型加载完成，共 {len(names)} 个类别")

# 找到 person 类的索引
if USE_COCO:
    person_cls_id = 0  # COCO 中 person 是第 0 类
else:
    person_cls_id = None
    for i, name in enumerate(names):
        if name.lower() == PERSON_CLASS:
            person_cls_id = i
            break
    if person_cls_id is None:
        print(f"警告：模型中找不到 '{PERSON_CLASS}' 类！")
        print(f"可用类别: {names}")
        sys.exit(1)

print(f"目标类别: '{names[person_cls_id]}' (cls={person_cls_id})")

# ==================== 打开摄像头 ====================
cap = cv2.VideoCapture(CAMERA_ID)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print(f"错误：无法打开摄像头 (id={CAMERA_ID})")
    sys.exit(1)

print(f"\n✅ 摄像头已打开，开始实时检测...")
print(f"   置信度阈值: {CONF_THRESH}  |  面积阈值: {AREA_THRESH}  |  防抖帧数: {DEBOUNCE_FRAMES}")
print(f"   按 'q' 退出 | 按 'c' 切换COCO/自训模型\n")

# ==================== 状态追踪 ====================
person_present = False       # 当前是否检测到小人
absent_counter = 0           # 连续未检测到的帧数
last_detection_area = 0      # 最后一次检测到的面积
last_detection_conf = 0.0    # 最后一次检测到的置信度

# ==================== 主循环 ====================
while True:
    ret, frame = cap.read()
    if not ret:
        print("警告：无法读取摄像头画面")
        time.sleep(0.1)
        continue

    h, w = frame.shape[:2]

    # -------- YOLOv5 推理 --------
    with torch.no_grad():
        img = letterbox(frame, new_shape=IMG_SIZE)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        pred = model(img, augment=False)[0]
        pred = non_max_suppression(pred, CONF_THRESH, IOU_THRESH, classes=[person_cls_id], agnostic=False)

    # -------- 解析检测结果 --------
    person_this_frame = False
    best_conf = 0
    best_area = 0

    for det in pred:
        if det is not None and len(det):
            for *xyxy, conf, cls in det:
                conf_val = float(conf)
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                area = (x2 - x1) * (y2 - y1)

                if conf_val >= CONF_THRESH and area >= AREA_THRESH:
                    person_this_frame = True
                    if conf_val > best_conf:
                        best_conf = conf_val
                        best_area = area

                    # 缩放坐标回原始分辨率
                    scale_x = w / IMG_SIZE
                    scale_y = h / IMG_SIZE
                    x1_scaled = int(x1 * scale_x)
                    y1_scaled = int(y1 * scale_y)
                    x2_scaled = int(x2 * scale_x)
                    y2_scaled = int(y2 * scale_y)

                    # 画框
                    cv2.rectangle(frame, (x1_scaled, y1_scaled), (x2_scaled, y2_scaled), (0, 0, 255), 2)
                    label = f"PERSON {conf_val:.2f} A:{int(area)}"
                    cv2.putText(frame, label, (x1_scaled, y1_scaled - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # -------- 状态变化检测 --------
    if person_this_frame:
        absent_counter = 0
        last_detection_area = best_area
        last_detection_conf = best_conf
        if not person_present:
            person_present = True
            print(f">>> 检测到小人！置信度={best_conf:.2f} 面积={best_area} @{time.strftime('%H:%M:%S')}")
    else:
        if person_present:
            absent_counter += 1
            if absent_counter >= DEBOUNCE_FRAMES:
                person_present = False
                absent_counter = 0
                print(f"<<< 小人已离开 @{time.strftime('%H:%M:%S')}")

    # -------- 状态栏显示 --------
    if person_present:
        status = "PERSON DETECTED - STOP!"
        status_color = (0, 0, 255)  # 红色
    else:
        status = "NO PERSON - GO"
        status_color = (0, 255, 0)  # 绿色

    # 顶部状态栏
    cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    # 底部信息栏
    cv2.rectangle(frame, (0, h - 30), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"Conf: {CONF_THRESH} | Area: {AREA_THRESH} | Debounce: {DEBOUNCE_FRAMES} | q=quit c=switch",
                (5, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Person Detection Test", frame)

    # -------- 按键处理 --------
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        # 切换模型（调试用）
        USE_COCO = not USE_COCO
        model_path = COCO_MODEL_PATH if USE_COCO else MODEL_PATH
        if os.path.exists(model_path):
            print(f"\n切换模型: {model_path}")
            model = attempt_load(model_path, map_location=device)
            names = model.module.names if hasattr(model, "module") else model.names
            if USE_COCO:
                person_cls_id = 0
            else:
                person_cls_id = None
                for i, name in enumerate(names):
                    if name.lower() == PERSON_CLASS:
                        person_cls_id = i
                        break
            print(f"目标类别: '{names[person_cls_id]}' (cls={person_cls_id})")
        else:
            print(f"模型不存在: {model_path}")

# ==================== 清理 ====================
cap.release()
cv2.destroyAllWindows()
print("\n程序已退出")
