# 🎭 End-to-End Face Expression  Recognition(FER) Classifier

這個儲存庫實作了一個基於 **卷積神經網路（CNN）** 的人臉表情辨識端到端分類系統。專案專注於**防禦性軟體工程設計**、**影像通道安全防護**與**動態特徵張量推算**，具備高度的工業級複用價值。

## 🎯 專案核心工程亮點

* **防禦性動態尺寸適應 (Dynamic Input Adaptation)**：
  捨棄傳統固定的硬編碼維度，內部設計 `_get_conv_output_shape` 機制，在模型初始時自動模擬前向傳播，藉此動態推導全連接層（Fully Connected Layer）的輸入特徵數。不論輸入為 48 × 48 (FER2013 標準) 還是 64 × 64 影像，皆能完美相容。
* **強健性影像通道保護**：
  在 `Face Expression Dataset` 級別強制進行 `.convert('L')` 灰階轉換與像素正規化（Scaling to `[0, 1]`），徹底杜絕跨作業系統讀取圖片時發生的 3 通道/1 通道混雜所導致的神經網路崩潰。
* **指標監控優化流程 (Metric-Driven Training)**：
  `train_one_epoch` API 內建批次指標追蹤（Loss & Accuracy 實時累加統計），便於外部系統進行 Logs 監控、隨時介接 TensorBoard 或 Weights & Biases 等 MLOps 工具。

## 📁 檔案說明
* `models.py`：純 PyTorch 的核心 CNN 網路架構與自訂 Dataset 原始碼（極致乾淨，便於技術 Review）。

## 🛠 調用程式碼範例 (Usage Example)
```python
from models import FaceExpressionNet, FaceExpressionDataset
import torch

# 1. 建立模型 (支援輸入 1 通道灰階圖, 尺寸 48x48, 分類數為 7)
model = FaceExpressionNet(input_size=48, num_classes=7)

# 2. 模擬一組 Dataloader 資料 (Batch=2, Channels=1, H=48, W=48)
mock_images = torch.randn(2, 1, 48, 48)
mock_labels = torch.tensor([3, 5])
mock_loader = [(mock_images, mock_labels)]

# 3. 測試前向傳播
outputs = model(mock_images)
print("模型輸出維度：", outputs.shape) # torch.Size([2, 7])
```
