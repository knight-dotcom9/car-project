import cv2
import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ===================== 路径配置 =====================
RAW_IMG_DIR = "../../data/images"
HSV_IMG_DIR = "../../data/hsv_img"
AUG_IMG_DIR = "../../data/aug_img"
LABEL_FILE = "../../data/labels.txt"  # 你的标签文件

os.makedirs(RAW_IMG_DIR, exist_ok=True)
os.makedirs(HSV_IMG_DIR, exist_ok=True)
os.makedirs(AUG_IMG_DIR, exist_ok=True)


# ===================== 1. HSV提取车道线 =====================
def lane_hsv():
    print("正在提取车道线...")
    lower = np.array([0, 63, 149])
    upper = np.array([89, 255, 255])
    for name in os.listdir(RAW_IMG_DIR):
        if name.endswith(('jpg', 'png')):
            img = cv2.imread(os.path.join(RAW_IMG_DIR, name))
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, lower, upper)
            cv2.imwrite(os.path.join(HSV_IMG_DIR, name), mask)
    print("✅ 二值图提取完成！")


# ===================== 2. 在线数据增强 =====================
def add_noise(img):
    black = np.where(img == 0)
    num = int(len(black[0]) * random.uniform(0.01, 0.02))
    idx = np.random.choice(len(black[0]), num, replace=False)
    img[black[0][idx], black[1][idx]] = 255
    return img


def morph(img):
    k = np.ones((2, 2), np.uint8)
    return cv2.dilate(img, k, 1) if random.random() > 0.5 else cv2.erode(img, k, 1)


# ===================== 3. PyTorch数据集：读取图片+标签 =====================
class LaneDataset(Dataset):
    def __init__(self, img_dir, label_file, train=True):
        self.img_dir = img_dir
        self.train = train
        # 读取标签文件
        self.data = []
        with open(label_file, 'r', encoding='utf-8') as f:
            for line in f:
                name, steer = line.strip().split()
                self.data.append((name, float(steer)))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        name, steer = self.data[idx]
        img = cv2.imread(os.path.join(self.img_dir, name), 0)

        if self.train:
            img = add_noise(img)
            img = morph(img)

        img = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        label = torch.tensor([steer], dtype=torch.float32)
        return img, label


# ===================== 4. 简易模型 =====================
class LaneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2), nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Linear(32 * 30 * 30, 1)

    def forward(self, x):
        return self.fc(self.conv(x))


# ===================== 5. 训练主程序 =====================
if __name__ == "__main__":
    # 1. 提取二值图
    lane_hsv()

    # 2. 检查标签文件是否存在
    if not os.path.exists(LABEL_FILE):
        print(f"\n❌ 错误：未找到标签文件 {LABEL_FILE}")
        print("👉 请先创建 labels.txt，格式：img_001.jpg 0.0")
        exit()

    # 3. 加载数据
    dataset = LaneDataset(HSV_IMG_DIR, LABEL_FILE, train=True)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # 4. 初始化模型
    model = LaneModel()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    # 5. 开始训练
    print("\n开始训练！")
    model.train()
    for epoch in range(10):
        total_loss = 0
        for imgs, labels in loader:
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"轮次 {epoch + 1} | 损失: {total_loss:.2f}")

    # 6. 保存模型
    torch.save(model.state_dict(), "../../model/lane_model.pth")
    print("\n🎉 训练完成！模型已保存！")