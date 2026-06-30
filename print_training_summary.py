"""
训练历史查看器 - 打印 ResNet-50 和 EfficientNet 的训练轮数及关键指标
"""

import os
import pickle

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ==================== PyTorch ResNet-50 (20轮) ====================
print("=" * 60)
print("📊 PyTorch + ResNet-50 训练记录（共 20 轮）")
print("=" * 60)

resnet_history_path = os.path.join(PROJECT_ROOT, "checkpoints", "pytorch", "history.pkl")

if os.path.exists(resnet_history_path):
    with open(resnet_history_path, "rb") as f:
        resnet_history = pickle.load(f)
    
    epochs = len(resnet_history['train_loss'])
    print(f"✅ 实际记录轮数: {epochs} 轮（目标 20 轮）")
    print(f"   最佳验证准确率: {max(resnet_history['val_acc']):.4f} ({max(resnet_history['val_acc'])*100:.2f}%)")
    print(f"   最终训练准确率: {resnet_history['train_acc'][-1]:.4f} ({resnet_history['train_acc'][-1]*100:.2f}%)")
    print(f"   最终验证准确率: {resnet_history['val_acc'][-1]:.4f} ({resnet_history['val_acc'][-1]*100:.2f}%)")
    print(f"   最终训练损失: {resnet_history['train_loss'][-1]:.4f}")
    print(f"   最终验证损失: {resnet_history['val_loss'][-1]:.4f}")
    
    # 打印每轮明细（前10轮 + 后10轮）
    print("\n📋 每轮明细（前10轮）:")
    for i in range(min(10, epochs)):
        print(f"   第{i+1:2d}轮: Train Acc={resnet_history['train_acc'][i]:.4f}, Val Acc={resnet_history['val_acc'][i]:.4f}")
    
    if epochs > 20:
        print("   ... 中间省略 ...")
        print("\n📋 每轮明细（后10轮）:")
        for i in range(epochs - 10, epochs):
            print(f"   第{i+1:2d}轮: Train Acc={resnet_history['train_acc'][i]:.4f}, Val Acc={resnet_history['val_acc'][i]:.4f}")
    else:
        # 如果正好20轮或更少，显示全部
        if epochs > 10:
            print("\n📋 剩余轮次:")
            for i in range(10, epochs):
                print(f"   第{i+1:2d}轮: Train Acc={resnet_history['train_acc'][i]:.4f}, Val Acc={resnet_history['val_acc'][i]:.4f}")
    
    # 提取最佳轮次
    best_idx = resnet_history['val_acc'].index(max(resnet_history['val_acc']))
    print(f"\n🏆 最佳轮次: 第 {best_idx+1} 轮 (Val Acc={resnet_history['val_acc'][best_idx]:.4f})")
else:
    print("❌ 未找到 ResNet-50 训练历史文件")

# ==================== TensorFlow EfficientNet (35轮) ====================
print("\n" + "=" * 60)
print("📊 TensorFlow + EfficientNet-B0 训练记录（共 35 轮）")
print("=" * 60)

eff_history_path = os.path.join(PROJECT_ROOT, "checkpoints", "tensorflow", "efficientnet_b0", "history.pkl")

if os.path.exists(eff_history_path):
    with open(eff_history_path, "rb") as f:
        eff_history = pickle.load(f)
    
    # 兼容不同的键名
    if 'train_loss' in eff_history:
        epochs = len(eff_history['train_loss'])
        train_acc_key = 'train_acc'
        val_acc_key = 'val_acc'
        train_loss_key = 'train_loss'
        val_loss_key = 'val_loss'
    else:
        epochs = len(eff_history['loss'])
        train_acc_key = 'accuracy'
        val_acc_key = 'val_accuracy'
        train_loss_key = 'loss'
        val_loss_key = 'val_loss'
    
    print(f"✅ 实际记录轮数: {epochs} 轮（目标 35 轮）")
    print(f"   最佳验证准确率: {max(eff_history[val_acc_key]):.4f} ({max(eff_history[val_acc_key])*100:.2f}%)")
    print(f"   最终训练准确率: {eff_history[train_acc_key][-1]:.4f} ({eff_history[train_acc_key][-1]*100:.2f}%)")
    print(f"   最终验证准确率: {eff_history[val_acc_key][-1]:.4f} ({eff_history[val_acc_key][-1]*100:.2f}%)")
    print(f"   最终训练损失: {eff_history[train_loss_key][-1]:.4f}")
    print(f"   最终验证损失: {eff_history[val_loss_key][-1]:.4f}")
    
    print("\n📋 每轮明细（前10轮）:")
    for i in range(min(10, epochs)):
        print(f"   第{i+1:2d}轮: Train Acc={eff_history[train_acc_key][i]:.4f}, Val Acc={eff_history[val_acc_key][i]:.4f}")
    
    if epochs > 20:
        print("   ... 中间省略 ...")
        print("\n📋 每轮明细（后10轮）:")
        for i in range(epochs - 10, epochs):
            print(f"   第{i+1:2d}轮: Train Acc={eff_history[train_acc_key][i]:.4f}, Val Acc={eff_history[val_acc_key][i]:.4f}")
    else:
        if epochs > 10:
            print("\n📋 剩余轮次:")
            for i in range(10, epochs):
                print(f"   第{i+1:2d}轮: Train Acc={eff_history[train_acc_key][i]:.4f}, Val Acc={eff_history[val_acc_key][i]:.4f}")
    
    best_idx = eff_history[val_acc_key].index(max(eff_history[val_acc_key]))
    print(f"\n🏆 最佳轮次: 第 {best_idx+1} 轮 (Val Acc={eff_history[val_acc_key][best_idx]:.4f})")
else:
    print("❌ 未找到 EfficientNet 训练历史文件")

print("\n" + "=" * 60)
print("📁 报告已打印完毕")

# ==================== 可选：保存到文本文件 ====================
save_to_file = input("\n是否将报告保存到文本文件？(y/n): ").strip().lower()
if save_to_file == 'y':
    import sys
    from io import StringIO
    
    # 捕获输出
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    
    # 重新执行打印逻辑（简化版，直接重跑一次）
    # 这里为了简洁，我们直接重新运行脚本并捕获输出
    # 但由于代码结构，我们采用更简单的方式：手动写入关键数据
    with open("training_summary.txt", "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("📊 训练历史汇总报告\n")
        f.write("=" * 60 + "\n\n")
        
        # ResNet
        if os.path.exists(resnet_history_path):
            with open(resnet_history_path, "rb") as rf:
                rh = pickle.load(rf)
            f.write("【PyTorch ResNet-50】共 20 轮\n")
            f.write(f"  最佳验证准确率: {max(rh['val_acc']):.4f}\n")
            f.write(f"  最终验证准确率: {rh['val_acc'][-1]:.4f}\n\n")
        
        # EfficientNet
        if os.path.exists(eff_history_path):
            with open(eff_history_path, "rb") as rf:
                eh = pickle.load(rf)
            if 'train_loss' in eh:
                val_acc = eh['val_acc']
            else:
                val_acc = eh['val_accuracy']
            f.write("【TensorFlow EfficientNet-B0】共 35 轮\n")
            f.write(f"  最佳验证准确率: {max(val_acc):.4f}\n")
            f.write(f"  最终验证准确率: {val_acc[-1]:.4f}\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("📁 报告已保存至: training_summary.txt\n")
    
    sys.stdout = old_stdout
    print("✅ 报告已保存至: training_summary.txt")