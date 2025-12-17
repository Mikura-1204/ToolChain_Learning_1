import torch
import torch.nn as nn

class My_MLP(nn.Module):
    """测试处理FasionMNIST的多层感知机"""
    
    def __init__(self):
        super().__init__()
        
        self.inputlayer = nn.Linear(28*28, 56*56)
        self.hiddenlayer_1 = nn.Linear(56*56, 56*56)
        self.hiddenlayer_2 = nn.Linear(56*56, 56*56)
        self.outputlayer = nn.Linear(56*56, 10)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.inputlayer(x))
        x = torch.relu(self.hiddenlayer_1(x))
        x = torch.relu(self.hiddenlayer_2(x))
        x = self.outputlayer(x)  # 通常输出层不加激活（配合 CrossEntropyLoss）
        return x