import os
import torch
import numpy as np
from queue import Queue
import threading
import time
import psutil

class GPUManager:

    def __init__(self):
        self.available_gpus = self._get_available_gpus()
        self.gpu_queue = Queue()
        self.lock = threading.Lock()
        self.gpu_status = {gpu_id: "空闲" for gpu_id in self.available_gpus}
        self.gpu_assigned_to = {gpu_id: None for gpu_id in self.available_gpus}

        for gpu_id in self.available_gpus:
            self.gpu_queue.put(gpu_id)

        if self.available_gpus:
            print(f"GPUManager已初始化，可用GPU: {len(self.available_gpus)}个 - {self.available_gpus}")
        else:
            print("警告：未检测到可用GPU，将使用CPU进行计算")

    def _get_available_gpus(self):

        if not torch.cuda.is_available():
            return []

        n_gpus = torch.cuda.device_count()

        if "CUDA_VISIBLE_DEVICES" in os.environ:
            cuda_visible_devices = os.environ["CUDA_VISIBLE_DEVICES"].split(',')
            available_gpus = [int(gpu_id) for gpu_id in cuda_visible_devices if gpu_id.strip()]

            return list(range(len(available_gpus)))

        return list(range(n_gpus))

    def get_gpu(self):

        with self.lock:

            if not self.available_gpus or self.gpu_queue.empty():
                print("警告: 所有GPU都在使用中，此trial将在CPU上运行")
                return torch.device("cpu"), None

            gpu_id = self.gpu_queue.get()
            device = torch.device(f"cuda:{gpu_id}")

            self.gpu_status[gpu_id] = "使用中"
            self.gpu_assigned_to[gpu_id] = threading.current_thread().name

            status_str = " | ".join([f"GPU {gid}: {self.gpu_status[gid]}" for gid in self.available_gpus])
            print(f"GPU状态: {status_str}")
            print(f"已分配GPU {gpu_id}给线程 {threading.current_thread().name}")

            return device, gpu_id

    def release_gpu(self, gpu_id):

        with self.lock:
            if gpu_id is not None and gpu_id in self.available_gpus:

                if self.gpu_status[gpu_id] == "使用中":

                    self.gpu_status[gpu_id] = "空闲"
                    self.gpu_assigned_to[gpu_id] = None
                    self.gpu_queue.put(gpu_id)

                    thread_name = threading.current_thread().name
                    print(f"线程 {thread_name} 释放GPU {gpu_id}回资源池")

                    status_str = " | ".join([f"GPU {gid}: {self.gpu_status[gid]}" for gid in self.available_gpus])
                    print(f"GPU状态更新: {status_str}")
                else:
                    print(f"警告: 尝试释放未被使用的GPU {gpu_id}")
            elif gpu_id is not None:
                print(f"警告: 尝试释放无效的GPU ID: {gpu_id}")

    def get_next_available_gpu(self):

        max_wait_time = 5
        start_time = time.time()

        while time.time() - start_time < max_wait_time:
            with self.lock:
                if not self.gpu_queue.empty():
                    gpu_id = self.gpu_queue.get()
                    device = torch.device(f"cuda:{gpu_id}")

                    self.gpu_status[gpu_id] = "使用中"
                    self.gpu_assigned_to[gpu_id] = threading.current_thread().name

                    print(f"动态分配: 线程 {threading.current_thread().name} 获得GPU {gpu_id}")
                    return device, gpu_id

            time.sleep(0.5)

        print(f"等待GPU超时，线程 {threading.current_thread().name} 将使用CPU")
        return torch.device("cpu"), None

def get_trial_device(trial):

    return gpu_manager.get_next_available_gpu()

def release_trial_gpu(gpu_id):

    gpu_manager.release_gpu(gpu_id)

gpu_manager = GPUManager()

def print_system_info():

    cpu_count = psutil.cpu_count(logical=True)
    cpu_percent = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()

    print(f"\n系统信息:")
    print(f"CPU核心数: {cpu_count}, 当前使用率: {cpu_percent}%")
    print(f"内存: 总量={memory.total/(1024**3):.1f}GB, "
          f"已用={memory.used/(1024**3):.1f}GB ({memory.percent}%)")

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"\nGPU信息:")
        print(f"可用GPU数: {gpu_count}")

        for i in range(gpu_count):
            try:
                gpu_name = torch.cuda.get_device_name(i)
                gpu_mem = torch.cuda.get_device_properties(i).total_memory / (1024**3)
                gpu_mem_allocated = torch.cuda.memory_allocated(i) / (1024**3)
                gpu_utilization = gpu_mem_allocated / gpu_mem * 100

                print(f"  GPU {i}: {gpu_name}")
                print(f"    内存: 总量={gpu_mem:.1f}GB, "
                      f"已分配={gpu_mem_allocated:.1f}GB ({gpu_utilization:.1f}%)")
            except:
                print(f"  GPU {i}: 无法获取设备信息")
    else:
        print("\n未检测到可用的GPU")
