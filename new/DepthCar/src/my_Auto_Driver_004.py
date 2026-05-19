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

           # 人行横道   上坡标识    限速标识    解除限速    红灯下限    红灯上限
area_sets = [200,      750,      1000,      1000,    280 , 1000]                        # 各交通标志面积值

        # 直路+U形弯    人行横道与上坡之间    上坡之后      限速    解除限速+S弯   绿灯冲刺路段
vel_sets = [1560,       1545,             1550,     1555,    1560,         1560]            # 各路段速度值设置
coe_sets = [1.75,        0.3,               0.6,       0.4,       1,          1.2]             # 各路段转向系数设置
sets_pointer = 0
fast_mode = 0
# 速度
vel = vel_sets[sets_pointer]
# 转向角
angle = 1500


t = 0
num = 0
frame_counter = 0
counter = 0
q = Queue()
ser = None


def clear_img_txt():
    # 清空图片
    os.system('rm ../data/running_img/*')
    # 清空操作记录
    with open('../data/running_data.txt', 'w') as f:
        f.truncate(0)
        f.close()

def lane():
    global vel
    global angle
    global t
    global t_end
    global num
    global frame_counter
    global ser
    global vel_sets     # 各路段速度值设置
    global coe_sets    # 各路段转向系数设置
    global sets_pointer
    global fast_mode

    def dataset(frame):
        lower_hsv = np.array([25, 28, 170])
        upper_hsv = np.array([83, 190, 255])
        # lower_hsv = np.array([25, 28, 170])
        # upper_hsv = np.array([83, 190, 255])
        # lower_hsv = np.array([25, 5, 241])
        # upper_hsv = np.array([86, 190, 255])
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lowerb=lower_hsv, upperb=upper_hsv)
        img = Image.fromarray(mask)
        img = img.resize((120, 120), Image.ANTIALIAS)
        img = np.array(img).astype(np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = img.transpose((2, 0, 1))
        img = img[(2, 1, 0), :, :] / 255.0
        img = np.expand_dims(img, axis=0)
        return img, mask

    # 加载模型
    save_path = "../model/model_infer"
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
            img, mask = dataset(frame)
            result = exe.run(program=infer_program, feed={feeded_var_names[0]: img}, fetch_list=target_var)
            angle = result[0][0][0]
            # angle = int(angle + 0.5)
            angle = int((angle - 1500) * coe_sets[sets_pointer] + 1500)
            if angle < 1100:
                angle = 1100
            if angle > 1900:
                angle = 1900

            if not q.empty() and num == 0:
                vel = q.get()
                # print('vel=', vel)
                if vel == 1499:
                    num = 1
                ser.write(car_drive(vel, 1500))

            elif not q.empty():
                a = q.get()
                pass
            if vel == 1499 and num == 1:    # 人行横道 与 上坡 停车
                time.sleep(3)
                sets_pointer = 1
                vel = vel_sets[sets_pointer]
                angle = int((angle - 1500) * coe_sets[sets_pointer] + 1500)
                num = 2
                ser.write(car_drive(vel, angle))
            if num == 2:                    # 人行横道 与 上坡 停车之后
                t += 1
                if int(t) >= 70:
                    num = 0
                    t = 0
                    t_end = 0
                    sets_pointer = 2
                    vel = 1550#vel_sets[sets_pointer]
                    angle = int((angle - 1500) * coe_sets[sets_pointer] + 1500)

            ser.write(car_drive(vel, angle))
            if fast_mode == 0:
                cv2.imshow('lane', mask) #frame
                # cv2.imwrite('../data/images/' + str(frame_counter) + '.jpg', frame)
                # frame_counter = frame_counter + 1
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
    global angle
    global counter
    global area_sets  # 各交通标志面积值
    global vel_sets  # 各路段速度值设置
    global sets_pointer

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
                        if conf >= 0.70:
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
                            print(label)
                            area = (coor[2] - coor[0]) * (coor[3] - coor[1])
                            print(area)
                            cv2.putText(image, label, (50, 350), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            cv2.putText(image, str(area), (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            if label == 'cancel_10':
                                # 限速解除
                                if area >= area_sets[3]:
                                    print('解除限速')
                                    sets_pointer = 4
                                    vel = vel_sets[sets_pointer]
                                    q.put(vel)
                            elif label == 'crossing':
                                if area >= area_sets[0]:
                                    print('人行道')
                                    vel = 1499
                                    q.put(vel)
                            elif label == 'limit_10':
                                if area >= area_sets[2]:
                                    print('限速')
                                    time.sleep(6)
                                    sets_pointer = 3
                                    vel = vel_sets[sets_pointer]
                                    q.put(vel)
                            elif label == 'turn_left':
                                # print('左转')
                                pass
                            elif label == 'uphill_slope':
                                if area >= area_sets[1]:

                                    print('上坡,', area)
                                    vel = 1499
                                    q.put(vel)
                            elif label == 'paper_red':
                                # if 620 >= area >= 535:
                                if area_sets[5] >= area >= area_sets[4]:
                                    print('红灯,', area)
                                    #vel = 1502
                                    vel = 1498
                                    q.put(vel)
                            elif label == 'paper_greend':
                                if area >= 0:
                                    print('绿灯')
                                    sets_pointer = 5
                                    vel = vel_sets[sets_pointer]
                                    q.put(vel)

                        del coor
            if fast_mode == 0:
                cv2.imshow('sign', image)
                # cv2.imwrite('../data/running_img/' + str(counter) + '.jpg', image)
                # counter += 1
            k = cv2.waitKey(1)
            if k == 27:
                cv2.destroyAllWindows()
                cap.release()
                sys.exit(0)
                break
        else:
            print('sign相机打不开')


if __name__ == '__main__':
    clear_img_txt()
    lane_run = Process(target=lane)
    sign_run = Process(target=sign)

    lane_run.start()
    sign_run.start()
