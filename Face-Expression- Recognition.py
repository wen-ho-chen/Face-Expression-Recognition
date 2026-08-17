import torch
import torch.nn as nn
from PIL import Image
import numpy as np

class FaceExpressionDataset(torch.utils.data.Dataset):
   
    def __init__(self, data, augment=None):
        self.data = data
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 確保讀取為灰階影像 (Grayscale, 1通道)
        img = Image.open(self.data[idx][0]).convert('L')
        
        if self.augment is not None:
            img = self.augment(img)
        else:
            # 基本轉換：轉為張量並縮放像素至 [0, 1] 區間
            img = torch.from_numpy(np.array(img)).float().unsqueeze(0) / 255.0
            
        label = self.data[idx][1]
        return img, label


class FaceExpressionNet(nn.Module):
    """
    動態維度卷積神經網路 (Flexible CNN Classification Network)
    自動根據輸入影像尺寸推算全連接層維度，具備高度強健性與可複用性。
    """
    def __init__(self, input_size=64, num_classes=7):
        super(FaceExpressionNet, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.05),
            nn.MaxPool2d((2, 2)),
        )
        
        # 動態計算卷積後的特徵維度，杜絕硬編碼 (Hardcoding 64*32*32)
        self.num_features = self._get_conv_output_shape(input_size)
        
        self.fc = nn.Sequential(
            nn.Linear(self.num_features, num_classes),
        )

    def _get_conv_output_shape(self, input_size):
        """防禦性設計：動態推算 Flatten 後的總特徵數"""
        with torch.no_grad():
            mock_input = torch.zeros(1, 1, input_size, input_size)
            mock_output = self.conv(mock_input)
            return int(np.prod(mock_output.shape[1:]))

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(start_dim=1)
        return self.fc(x)


def train_one_epoch(train_loader, model, loss_fn, optimizer, device):
    """執行單一 Epoch 的模型權重更新與指標計算"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for img, label in train_loader:
        img, label = img.to(device), label.to(device)
        
        optimizer.zero_grad()
        output = model(img)
        loss = loss_fn(output, label)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * img.size(0)
        _, predicted = torch.max(output, 1)
        total += label.size(0)
        correct += (predicted == label).sum().item()
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc
