"""
生成完整微调数据集 (全部2046条数据)
"""
import sys
import os

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from build_finetuning_dataset import build_finetuning_data

if __name__ == "__main__":
    print("=" * 80)
    print("开始生成完整微调数据集")
    print("=" * 80)
    print("\n注意: 这将生成全部2046条数据 (1023对正负样本)")
    print("预计需要几分钟时间...\n")
    
    # 生成全部数据
    build_finetuning_data(num_samples=2046)
    
    print("\n" + "=" * 80)
    print("完整数据集生成完成!")
    print("=" * 80)
    print("\n下一步:")
    print("1. 检查生成的文件: training_finetuning_dataset.jsonl")
    print("2. 使用该数据集进行Qwen3-8B模型微调")
    print("3. 参考训练脚本: ../外部参考资料/train_qw3_lora.sh")
