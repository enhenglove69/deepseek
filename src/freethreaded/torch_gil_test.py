import torch
import threading
import time
import sys

def check_gil_status():
    """检查当前 PyTorch 和 Python 是否支持 No-GIL"""
    print(f"🐍 Python Version: {sys.version.split()[0]}")
    print(f"🔥 PyTorch Version: {torch.__version__}")
    
    # 关键点：检查 Python 是否编译为 free-threaded
    is_freethreaded = sys._is_gil_enabled() is False if hasattr(sys, "_is_gil_enabled") else False
    print(f"🔓 GIL Disabled (Free-threaded): {'✅ YES' if is_freethreaded else '❌ NO'}")

def torch_cpu_intensive_task(tensor_size, iterations):
    """执行密集的 PyTorch CPU 运算 (矩阵乘法)"""
    # 创建随机矩阵
    A = torch.randn(tensor_size, tensor_size)
    B = torch.randn(tensor_size, tensor_size)
    
    for _ in range(iterations):
        # 矩阵乘法是典型的计算密集型任务
        # 在 No-GIL 模式下，多个线程应该能并行发射 Kernel
        torch.matmul(A, B)

def run_torch_benchmark():
    print("\n🚀 开始 PyTorch 多线程基准测试...")
    
    check_gil_status()
    
    # 参数设置
    tensor_size = 512
    iterations = 200
    num_threads = 4
    
    print(f"\n📦 任务配置: {num_threads} 个线程并行执行矩阵乘法 ({tensor_size}x{tensor_size})")
    
    start_time = time.time()
    
    threads = []
    for i in range(num_threads):
        t = threading.Thread(target=torch_cpu_intensive_task, args=(tensor_size, iterations))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
        
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"⏱️  总耗时: {duration:.4f} 秒")
    
    # 小小发挥一下：计算每秒吞吐量 (Ops/sec)
    total_ops = num_threads * iterations
    ops_per_sec = total_ops / duration
    print(f"⚡ 吞吐量: {ops_per_sec:.2f} matmul/sec")
    print(f"✅ 测试完成")

if __name__ == "__main__":
    # 确保 PyTorch 限制内部并行度，强迫它依赖 Python 线程调度
    # 否则 PyTorch 内部的 OpenMP 可能会掩盖 Python 线程的效果
    torch.set_num_threads(1) 
    print("ℹ️  已设置 torch.set_num_threads(1) 以隔离测试 Python 线程性能")
    
    run_torch_benchmark()
