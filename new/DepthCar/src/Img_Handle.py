import cv2
import os
import numpy as np
from Create_Data_Liet import create_data
def lane_hsv():
    print('正在提取车道线信息，请勿停止程序....')
    img_path = "../data/images/"
    save_path = "../data/hsv_img/"
    img_name = os.listdir(img_path)
    lower_hsv = np.array([0, 63, 149])
    upper_hsv = np.array([89, 255, 255])
    # lower_hsv = np.array([28, 50, 100])
    # upper_hsv = np.array([60, 170, 255])
    for img in img_name:
        src = cv2.imread(img_path+img)
        hsv = cv2.cvtColor(src, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lowerb=lower_hsv, upperb=upper_hsv)
        # mask1 = cv.inRange(hsv, lowerb=lower_hsv1, upperb=upper_hsv1)
        # mask = mask0  # + mask1
        cv2.imwrite(save_path+img, mask)
    print('提取完成！')
lane_hsv()
create_data()
