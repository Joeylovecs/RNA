#!/usr/bin/env python3
"""
LoRA 权重合并脚本
将微调后的 LoRA 适配器合并到基座模型中
"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

def merge_lora(base_model_path, lora_model_path, merged_path):
    """
    合并 LoRA 权重到基座模型
    
    Args:
        base_model_path: 基座模型路径
        lora_model_path: LoRA 适配器路径
        merged_path: 合并后模型保存路径
    """
    print("=" * 60)
    print("  LoRA 权重合并工具")
    print("=" * 60)
    print(f"📦 基座模型: {base_model_path}")
    print(f"🔧 LoRA 路径: {lora_model_path}")
    print(f"💾 输出路径: {merged_path}")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(merged_path, exist_ok=True)

    # === 1. 加载基座模型 ===
    print("\n📥 加载基座模型...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print("✅ 基座模型加载完成")

    # === 2. 加载 tokenizer 并调整 embedding ===
    print("\n📥 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        print("✅ 添加 PAD token")
    
    model.resize_token_embeddings(len(tokenizer))
    print(f"✅ 调整 embedding 层大小: {len(tokenizer)}")

    # === 3. 加载 LoRA 适配器 ===
    print("\n📥 加载 LoRA 适配器...")
    model = PeftModel.from_pretrained(model, lora_model_path)
    print("✅ LoRA 适配器加载完成")

    # === 4. 合并权重 ===
    print("\n🔄 合并 LoRA 权重到基座模型...")
    model = model.merge_and_unload()
    print("✅ 权重合并完成")

    # === 5. 保存合并后的模型 ===
    print(f"\n💾 保存合并模型到: {merged_path}")
    model.save_pretrained(merged_path, safe_serialization=True)
    print("✅ 模型保存完成")

    # === 6. 保存 tokenizer ===
    print("\n💾 保存 tokenizer...")
    tokenizer.save_pretrained(merged_path)
    print("✅ Tokenizer 保存完成")

    print("\n" + "=" * 60)
    print("✅ 合并完成！")
    print("=" * 60)
    print(f"\n📁 合并后的模型位置: {merged_path}")
    print("\n🚀 下一步操作:")
    print("  1. 验证模型: python -c \"from transformers import AutoModelForCausalLM; \\")
    print(f"     model = AutoModelForCausalLM.from_pretrained('{merged_path}')\"")
    print("  2. 使用合并后的模型进行推理")
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("❌ 用法错误！")
        print("\n使用方法:")
        print("  python merge_lora.py <基座模型路径> <LoRA路径> <输出路径>")
        print("\n示例:")
        print("  python merge_lora.py \\")
        print("    /path/to/Qwen3-8B \\")
        print("    ./lora_final_best \\")
        print("    ./qwen3_8b_merged")
        sys.exit(1)

    base_model = sys.argv[1]
    lora_path = sys.argv[2]
    merged_path = sys.argv[3]
    
    # 验证路径存在
    if not os.path.exists(base_model):
        print(f"❌ 基座模型路径不存在: {base_model}")
        sys.exit(1)
    
    if not os.path.exists(lora_path):
        print(f"❌ LoRA 路径不存在: {lora_path}")
        sys.exit(1)
    
    merge_lora(base_model, lora_path, merged_path)
