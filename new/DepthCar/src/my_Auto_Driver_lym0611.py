from ctypes import *
import numpy as np
import cv2

import paddle.fluid as fluid
from PIL import Image
import paddle

paddle.enable_static()
import sys, os
import torch
import serial
from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import (non_max_suppression)
from utils.torch_utils import select_device
from multiprocessing import Process, Queue
import time
from hex_change import car_drive

# 速度
vel = 1580
# 转向角
angle = 1500
t = 0
num = 0
num_red = 0
isFirstU = 0
counter = 0
counter_lane = 0

q = Queue() # 创建队列
ser = None



def clear_img_txt():
    # 清空图片
    os.system('rm ../data/running_img/*')
    # 清空操作记录
    with open('../data/running_data.txt', 'w') as f:
        f.truncate(0)
        f.close()

def Turn_left():
    # 打开文件
    lst1_n = []
    with open('../data/running_data_0.txt', 'r', encoding="UTF-8") as f:
        for line in f:
            ls = line.split()
            vel =float(ls[1])
            angle = float(ls[2])
            lst_1= [vel,angle]
            lst1_n.append(lst_1)
    # print(lst1_n)
    return lst1_n


def lane():
    global vel
    global angle
    global t
    global t_end
    global num
    global num_red
    global ser
    global counter_lane
    global isFirstU

    def dataset(frame):
        lower_hsv = np.array([30, 55, 120])
        upper_hsv = np.array([90, 255, 255])
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lowerb=lower_hsv, upperb=upper_hsv)
        img = Image.fromarray(mask)
        img = img.resize((120, 120), Image.ANTIALIAS)
        img = np.array(img).astype(np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = img.transpose((2, 0, 1))
        img = img[(2, 1, 0), :, :] / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    # 加载模型===
    save_path = "../model/model_infer/"
    place = fluid.CPUPlace()
    exe = fluid.Executor(place)
    exe.run(fluid.default_startup_program())
    [infer_program, feeded_var_names, target_var] = fluid.io.load_inference_model(dirname=save_path, executor=exe)
    ser = serial.Serial('/dev/ttyACM0', 38400)
    time.sleep(1)
    cap = cv2.VideoCapture('/dev/cam_lane')
    while True:
        ret, frame = cap.read()
        if ret == True:
            img = dataset(frame)
            result = exe.run(program=infer_program, feed={feeded_var_names[0]: img}, fetch_list=target_var)
            angle = result[0][0][0]

# ========================== 转向值分段修正 ============================
#             vel = q.get()
            # 初始路段 (比例4：3)
            if vel == 1580:
                angle = int((angle - 1500) * 1 + 1500)
                # 由于遥控跑圈时的最大转向值为±400，根据初始路段的转向值判断是否进入第一个U形弯
                # 在第一个U形弯减速行驶以便检测人行横道
                if angle < 1100:
                    angle = 1100
                    vel = 1549
                if angle > 1900:
                    angle = 1900
                    vel = 1549
            # 第一个U形弯内
            elif vel == 1549:
                # print("u型弯")
                isFirstU = 1
                angle = int((angle - 1500) * 1 + 1500) ## U型弯转速变慢
                if angle < 1200:
                    angle = 1200
                if angle > 1800:
                    angle = 1800
            # 进入限速区 (暂不改已达到5秒要求)
            elif vel == 1555:
                angle = int((angle - 1500) * 0.8 + 1500)
                if angle < 500:
                    angle = 500
                if angle > 2500:
                    angle = 2500
            # 进入S弯
            elif vel == 1575:
                print("sssss")
                angle = int((angle - 1500) * 1 + 1500)
                if angle < 800:
                    angle = 800
                if angle > 1960:
                    angle = 1960
            # 进入环岛
            elif vel == 1551:
                # print("huandao")
                angle = int((angle - 1500) * 1 + 1500)
                if angle < 1200:
                    angle = 1200
                if angle > 1810:
                    angle = 1810
            # 直角弯之后
            elif vel == 1579:
                print("最后冲刺")
                angle = int((angle - 1500) * 1 + 1500)
                if angle < 1100:
                    angle = 1100
                if angle > 1900:
                    angle = 1900
            # elif vel == 9999:
            #     print("---------------------")
            #     data_lst = Turn_left()
            #     # if data_lst != None:
            #     for cp in data_lst:
            #         ser.write(car_drive(cp[0], cp[1]))
            #         print(cp[0], cp[1])
            #     vel = 1570
            #     q.put(vel)

                # print("zhijiao")
                # angle = int((angle - 1500) * 1 + 1500)
                # if angle < 1200:
                #     angle = 1200
                # if angle > 2300:
                #     angle = 2300


            # 其他路段
            else:
                print("elseelseelseelse")
                angle = int((angle - 1500) * 1 + 1500)
                if angle < 1100:
                    angle = 1500
                if angle > 1850:
                    angle = 1850

# ========================== 忽略冗余标志检测 ============================
            if not q.empty() and num == 0 and num_red == 0: # q.empty()判断q是否为空
                vel = q.get()
                # 接收到停车指令
                if vel == 1490 or vel == 1542:
                    num = 1
                # 进入S弯
                if vel == 1575:
                    num_red = 1
                ser.write(car_drive(vel, angle))
            elif not q.empty():
                a = q.get()
                pass

# ========================== 忽略冗余标志检测 ============================
            # 直角弯直角转向，不遵循标志识别控速
            if vel == 1542 and num == 1:
                print("last_turn")
                ser.write(car_drive(1542, 2700))
                time.sleep(1)
                vel = 1579
                ser.write(car_drive(vel, angle))
            # 停车等待3秒，不遵循标志识别控速
            if vel == 1490 and num == 1:
                time.sleep(0.5)
                ser.write(car_drive(vel, 1500))
                time.sleep(2)
                vel = 1570
                num = 2
                ser.write(car_drive(vel, angle))
            # 重新起步，越过需等待标志区，不遵循标志识别控速


            if num == 2:
                # 过第一个U形弯后限制转向系数与转向极限，防止车头剧烈摆动
                if isFirstU == 1:
                    angle = int((angle - 1500) * 1 + 1500)
                    if angle < 1500 - 600 * 2:
                        angle = 1500 - 600 * 2
                    if angle > 1500 + 600 * 2:
                        angle = 1500 + 600 * 2
                t += 1
                if int(t) >= 70: ## 70个周期？？
                    num = 0
                    t = 0
                    t_end = 0
                    isFirstU = 0
                    vel = 1560

            # S弯道 + 环岛 区忽略标志检测，以免红灯误判
            if num == 0 and num_red == 1:
                t += 1
                # print("忽略标志 ", t, ' 个周期')
                if int(t) >= 325:
                    num_red = 0
                    t = 0
                    t_end = 0
                    vel = 1551
            ser.write(car_drive(vel, angle))
            # cv2.imshow('lane', frame)
            # cv2.imwrite('../data/images/' + str(counter_lane) + '.jpg', frame)
            counter_lane += 1
            with open('../data/running_data.txt', 'a') as f:
                f.write(str(vel) + '\t' + str(angle) + '\n')
            if cv2.waitKey(1) == 27:
                ser.write(car_drive(1500, 1500))
                cv2.destroyAllWindows()
                cap.release()
                sys.exit(0)
                break
        else:
            print('lane相机打不开')


def sign():
    global vel
    global ser
    global angle
    global counter

    device = select_device('cpu')
    half = device.type != 'cpu'  # half precision only supported on CUDA
    weights = '../model/yolov5_model/best.pt'
    # Load model

    # 加载模型
    model = attempt_load(weights, map_location=device)  # load FP32 model
    # Get names and colors
    names = model.module.names if hasattr(model, 'module') else model.names
    cap = cv2.VideoCapture('/dev/cam_sign')
    print('打开相机')

    while True:
        ret, image = cap.read()
        if ret == True:
            # image = cv2.resize(image, (120, 120))
            with torch.no_grad():
                img = letterbox(image, new_shape=320)[0]
                img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
                img = np.ascontiguousarray(img)
                img = torch.from_numpy(img).to(device)
                img = img.half() if half else img.float()  # uint8 to fp16/32
                img /= 255.0  # 0 - 255 to 0.0 - 1.0
                if img.ndimension() == 3:
                    img = img.unsqueeze(0)
                pred = model(img, augment=False)[0]
                pred = non_max_suppression(pred, 0.4, 0.5, classes=False, agnostic=False)

                f = pred[0].tolist()

                for i, det in enumerate(pred):
                    for *xyxy, conf, cls in reversed(det):
                        coor = []
                        label = names[int(cls)]
                        conf = round(float(conf), 2)
                        if conf >= 0.80:
                            for i in xyxy:
                                i = i.tolist()
                                i = int(i)
                                # label = '%s %.2f' % (names[int(cls)], conf)
                                # print(conf)
                                coor.append(i)
                            cv2.rectangle(image, (int(coor[0] * 2), int(coor[1] * 2)),
                                          (int(coor[2] * 2), int(coor[3] * 2)),
                                          (0, 255, 0), 7)
                            label = str(label)
                            # print(last_label, ' ', label)
                            area = (coor[2] - coor[0]) * (coor[3] - coor[1])
                            print(area, ' ', vel)
                            if label != 'paper_red':
                                cv2.putText(image, label, (50, 350), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                                cv2.putText(image, str(area), (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            else:
                                cv2.putText(image, label, (400, 350), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                                cv2.putText(image, str(area), (400, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            if label == 'cancel_10':
                                # 限速解除
                                if area >= 500:
                                    print('解除限速')
                                    vel = 1575
                                    q.put(vel)
                            elif label == 'crossing':
                                if area >= 750:
                                    print('人行道')
                                    vel = 1490
                                    q.put(vel)
                            elif label == 'limit_10':
                                if area >= 1500:
                                    print('限速')
                                    vel = 1555
                                    q.put(vel)
                            elif label == 'turn_left':
                                pass
                            elif label == 'uphill_slope':
                                if area >= 1000:
                                    print('上坡,', area)
                                    vel = 1490
                                    q.put(vel)

                            elif label == 'paper_greend':
                                if area >= 1200:
                                    print('绿灯,', area)
                                    print('直角弯')
                                    vel = 1542
                                else:
                                    vel = 1556
                                    print("冲刺段")
                                q.put(vel)

                            elif label == 'paper_red':
                                if area >= 340:
                                    print('红灯,', area)
                                    vel = 1495
                                    q.put(vel)
                            last_label = label
                        del coor

            cv2.imshow('sign', image)
            cv2.imwrite('../data/running_img/' + str(counter) + '.jpg', image)
            counter += 1
            k = cv2.waitKey(1)
            if k == 27:
                cv2.destroyAllWindows()
                cap.release()
                sys.exit(0)
                break
        else:
            print('sign相机打不开')


if __name__ == '__main__':
    # Turn_left()
    clear_img_txt()
    lane_run = Process(target=lane)
    sign_run = Process(target=sign)

    lane_run.start()
    sign_run.start()
