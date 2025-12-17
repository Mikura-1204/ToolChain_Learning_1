import torch
import torchvision
from torch.utils.data import DataLoader
from torch.utils import data
from torchvision import datasets, transforms
# 通过ToTensor实例将图像数据从PIL类型变换成32位浮点数格式，
# 并除以255使得所有像素的数值均在0到1之间
trans = transforms.ToTensor()
mnist_train = torchvision.datasets.FashionMNIST(root="/home/ubuntu/wmy/Omelette_Workshop/", train=True, transform=trans, download = True)
mnist_test = torchvision.datasets.FashionMNIST(root="/home/ubuntu/wmy/Omelette_Workshop/", train=False, transform=trans, download = True)


class FashionMNIST_TestLoader:
    def __init__(self, root, batch_size):
        self.root = root
        self.batch_size = batch_size
        
    def get_loader(self):
        transform = transforms.Compose([
            transforms.ToTensor(),  # 将 PIL 图像或 NumPy 数组转为 Tensor，并自动归一化到 [0,1]
        ])

        # 加载训练集和测试集（如果已下载，会直接读取）
        train_dataset = datasets.FashionMNIST(
            root=self.root, train=True, download=False, transform=transform
        )
        test_dataset = datasets.FashionMNIST(
            root=self.root, train=False, download=False, transform=transform
        )

        # 创建 DataLoader
        batch_size = self.batch_size
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader