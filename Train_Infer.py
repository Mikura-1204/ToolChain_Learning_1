# Exp_Train.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torchvision
from torch.utils import data
from torchvision import transforms
import numpy as np
import torch.optim as optim
from tqdm import tqdm
from Dataset import FashionMNIST_TestLoader
from MLP import My_MLP
import time
import os
import csv
from typing import Dict, List
import torch.nn.functional as F

from Performance_Analyze import PerfAnalyzer


class Exp:
    """训练与推理实例类"""

    def __init__(self, args):
        self.args = args

        self.seed = args.seed
        self._set_seed(args.seed)
        self.device = torch.device(f'cuda:{args.gpu_id}' if args.use_gpu and torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device} 喵~")  # type:ignore

        self.infer_mode = args.infer_mode

        self.epoch_tra = args.epoch_tra
        self.epoch_inf = args.epoch_inf

        self.model = My_MLP().to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        self.dataset = FashionMNIST_TestLoader(args.dataset_root, args.batchsize)
        self.train_loader, self.test_loader = self.dataset.get_loader()

        self.save_dir = args.save_dir

    def _set_seed(self, seed):
        """设置随机种子"""
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

    def train_epoch(self, epoch):
        self.model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}/{self.args.epoch_tra} [Train]')

        for batch_idx, (data, labels) in enumerate(pbar):
            data, labels = data.to(self.device), labels.to(self.device)

            # 前向传播
            logits = self.model(data)
            loss = nn.CrossEntropyLoss()(logits, labels)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 累计损失
            total_loss += loss.item()

            # 计算准确率
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # 实时显示当前 batch 的 loss 和 running accuracy
            current_acc = 100. * correct / total
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{current_acc:.2f}%'
            })

        # 循环结束后计算整个 epoch 的指标
        avg_loss = total_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total

        print(f'\n=> Train Epoch {epoch} Summary: Avg Loss = {avg_loss:.4f}, Acc = {epoch_acc:.2f}%')

        return avg_loss, epoch_acc

    def infer_epoch(self, epoch, log_dir):
        """
        ✅ 不改训练主体逻辑，只把性能分析独立出去：
           - CUDA Event 计时
           - latency(p50/p90/p99)
           - throughput
           - peak memory
           - profiler trace（可选）
           - 保存 CSV/JSON
        """
        modes = ['eval_only', 'no_grad', 'inference_mode']

        # 确保日志目录存在
        os.makedirs(log_dir, exist_ok=True)

        # 初始化分析器（参数你可按需调整）
        analyzer = PerfAnalyzer(
            model=self.model,
            device=self.device,
            out_dir=log_dir,
            epoch=epoch,
            num_warmup=30,
            num_iters=200,
            do_profiler=True,              # 想加速就改 False
            profiler_active_steps=20,
            profiler_warmup_steps=5,
        )

        # 运行对比（返回格式兼容你原来的 infer_results）
        results = analyzer.run_modes_compare(
            loader=self.test_loader,
            modes=modes,
            save_prefix="infer_comparison",
            profiler_mode="inference_mode",  # profiler 只跑一次，默认 inference_mode
        )

        return results

    def run(self):
        """
        执行完整的训练 + 测试流程。
        """
        best_acc = 0.0
        for epoch in range(1, self.args.epoch_tra + 1):
            print(f"\n{'='*60}")
            print(f"Starting Epoch {epoch}/{self.args.epoch_tra}")
            print(f"{'='*60}")

            # 训练一个 epoch
            train_loss, train_acc = self.train_epoch(epoch)

            # 在每个 epoch 后执行三种推理模式的测试
            infer_results = self.infer_epoch(epoch, self.save_dir)

            # 可选：记录最佳准确率（以 'inference_mode' 为准）
            for res in infer_results:
                if res['mode'] == 'inference_mode':
                    current_acc = res['accuracy']
                    if current_acc > best_acc:
                        best_acc = current_acc
                        print(f"New best accuracy: {best_acc:.2f}%")

        print(f"\n Training completed. Best inference-mode accuracy: {best_acc:.2f}%")
