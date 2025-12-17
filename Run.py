import os
import sys
import argparse
import torch

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Train_Infer import Exp

def get_args():
    """配置训练参数"""
    parser = argparse.ArgumentParser(description='Project_1')
    
    parser.add_argument('--dataset_root', type=str, 
                    default='/home/ubuntu/wmy/Omelette_Workshop',
                    help='数据集路径')
    
    parser.add_argument('--batchsize', type=int,
                        default=128,
                        help='批次大小')
    
    parser.add_argument('--seed', type=int,
                        default=114514,
                        help='随机种子')
    
    parser.add_argument('--infer_mode', type=str, 
                    default="inference_mode",
                    help='训练方式')
    
    parser.add_argument('--epoch_tra', type=int, 
                    default=10,
                    help='训练轮次')
    
    parser.add_argument('--epoch_inf', type=int, 
                    default=20,
                    help='训练轮次')
    
    parser.add_argument('--lr', type=float,
                        default=0.01,
                        help='学习率')
    
    parser.add_argument('--weight_decay', type=float,
                        default=1e-4,
                        help='权重衰减')
    
    # ==================== GPU相关参数 ====================
    parser.add_argument('--use_gpu', type=bool,
                        default=True,
                        help='是否使用GPU')
    
    parser.add_argument('--gpu_id', type=int,
                        default=0,
                        help='GPU ID')
    
    # ==================== 保存相关参数 ====================
    parser.add_argument('--save_dir', type=str,
                        default='/home/ubuntu/wmy/Omelette_Workshop/Project_1_Result',
                        help='结果保存目录')
    
    args = parser.parse_args()
    return args

def print_args(args):
    """打印参数配置"""
    print("\n" + "=" * 80)
    print("预训练参数配置")
    print("=" * 80)
    print(f"数据集路径: {args.dataset_root}")
    print("-" * 80)
    print(f"使用GPU: {args.use_gpu}")
    if args.use_gpu:
        print(f"GPU ID: {args.gpu_id}")
        if torch.cuda.is_available():
            print(f"GPU名称: {torch.cuda.get_device_name(args.gpu_id)}")
        else:
            print("警告: CUDA不可用，将使用CPU训练")
    print(f"保存目录: {args.save_dir}")
    print("=" * 80 + "\n")
    
def main():
    """主函数"""
    # 获取参数
    args = get_args()
    
    # 打印参数
    print_args(args)
    
    # 创建实验对象
    experiment = Exp(args)
    
    # 运行预训练
    experiment.run()


if __name__ == '__main__':
    main()