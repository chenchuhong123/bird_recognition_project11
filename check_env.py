# check_env.py
import sys
import subprocess
import importlib.util

def check_package(pkg_name, import_name=None):
    """检查一个Python包是否已安装"""
    if import_name is None:
        import_name = pkg_name
    try:
        spec = importlib.util.find_spec(import_name)
        if spec is not None:
            print(f"✅ {pkg_name} 已安装")
            return True
        else:
            print(f"❌ {pkg_name} 未安装")
            return False
    except Exception:
        print(f"⚠️ 检查 {pkg_name} 时出错")
        return False

def check_torch_cuda():
    """检查PyTorch及CUDA状态"""
    try:
        import torch
        print(f"✅ PyTorch 版本: {torch.__version__}")
        print(f"   CUDA 是否可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   CUDA 版本 (PyTorch编译): {torch.version.cuda}")
            print(f"   GPU 数量: {torch.cuda.device_count()}")
            print(f"   当前GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("❌ PyTorch 未安装")

def check_tf_gpu():
    """检查TensorFlow及GPU状态"""
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow 版本: {tf.__version__}")
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"   TensorFlow 检测到 GPU: {len(gpus)} 个")
            for gpu in gpus:
                print(f"     - {gpu.name}")
        else:
            print("   TensorFlow 未检测到 GPU (可能运行在CPU模式)")
    except ImportError:
        print("❌ TensorFlow 未安装")

def main():
    print("="*40)
    print("开始环境检查...")
    print("="*40)

    # 1. 检查Python版本
    print(f"✅ Python 版本: {sys.version}")

    # 2. 检查关键库
    required_packages = [
        "torch", "torchvision", "tensorflow",
        "numpy", "matplotlib", "seaborn",
        "pandas", "PIL", "sklearn", "tqdm"
    ]
    for pkg in required_packages:
        check_package(pkg)

    # 3. 详细检查深度学习框架
    print("\n--- PyTorch 详情 ---")
    check_torch_cuda()
    print("\n--- TensorFlow 详情 ---")
    check_tf_gpu()

    print("\n" + "="*40)
    print("环境检查完成！")
    print("如果看到 ❌，请使用 pip install <包名> 进行安装。")
    print("="*40)

if __name__ == "__main__":
    main()
    