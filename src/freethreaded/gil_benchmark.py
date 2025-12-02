import threading
import time
import math

def cpu_intensive_task(n):
    """执行密集的CPU计算任务"""
    while n > 0:
        n -= 1
        math.sqrt(n * n + 1.5)

def run_benchmark():
    print(f"🚀 开始基准测试...")
    
    # 参数设置
    num_threads = 4        # 线程数
    iterations = 500_000_000 # 每个线程的迭代次数
    
    print(f"📦 任务配置: {num_threads} 个线程, 每个线程迭代 {iterations} 次")
    
    start_time = time.time()
    
    threads = []
    for _ in range(num_threads):
        t = threading.Thread(target=cpu_intensive_task, args=(iterations,))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
        
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"⏱️  总耗时: {duration:.4f} 秒")
    print(f"✅ 测试完成")

if __name__ == "__main__":
    run_benchmark()
