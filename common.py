from pathlib import Path
import hashlib
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
LABELS = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)   # 3x32x32 -> 32x32x32
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)                             # 长宽缩小一半
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # -> 64x16x16
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # -> 128x8x8
        self.bn3 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 4 * 4, 128)                     # 全连接层
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)                              # 输出 10 个类别

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 32x16x16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 64x8x8
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # 128x4x4
        x = x.view(x.size(0), -1)                        # 展平成一维
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def load_model():
    path = ROOT / "simplecnn.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "875d858be5fd10f3932f8674c82e0047669b0881dc5587f4b69bbdb1754e8b12":
        raise ValueError("请从实验三仓库重新获取 simplecnn.pt")
    model = SimpleCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def preprocess(image):
    from torchvision import transforms as T
    return T.Compose([T.Resize((32, 32)), T.ToTensor(),
                      T.Normalize((0.4914, 0.4822, 0.4465),
                                  (0.2470, 0.2435, 0.2616))])(image.convert("RGB"))


def dataset(train=False, download=False):
    from torchvision.datasets import CIFAR10
    data = ROOT / "data"
    shared = ROOT.parent / "data"
    if not (data / "cifar-10-batches-py").is_dir() and (shared / "cifar-10-batches-py").is_dir():
        data = shared
        download = False
    return CIFAR10(str(data), train=train, download=download, transform=preprocess)


def calibration_ids():
    return torch.randperm(50000, generator=torch.Generator().manual_seed(42))[5000:5512].tolist()
