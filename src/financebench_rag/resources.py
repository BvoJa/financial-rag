"""Sample process-tree RSS and GPU device memory, including the Ollama daemon."""

import os
import subprocess
import threading

import psutil


def gpu_memory():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    return {index.strip(): float(memory.strip()) * 1024 ** 2
            for index, memory in (line.split(",") for line in result.stdout.strip().splitlines())}


class ResourceMonitor:
    def __init__(self, ollama_pid=None, interval=0.5):
        self.roots = [psutil.Process(os.getpid())]
        if ollama_pid:
            self.roots.append(psutil.Process(ollama_pid))
        self.interval = interval
        self.stop = threading.Event()
        self.peak_rss = 0
        self.peak_gpu = {}
        self.samples = 0
        self.gpu_error = None
        self.rss_error = None

    def sample(self):
        processes = {}
        for root in self.roots:
            try:
                for process in [root, *root.children(recursive=True)]:
                    processes[process.pid] = process
            except psutil.Error as exc:
                self.rss_error = str(exc)
        rss = 0
        for process in processes.values():
            try:
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as exc:
                self.rss_error = str(exc)
        self.peak_rss = max(self.peak_rss, rss)
        try:
            for device, value in gpu_memory().items():
                self.peak_gpu[device] = max(self.peak_gpu.get(device, 0), value)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.gpu_error = str(exc)
        self.samples += 1

    def loop(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.sample()

    def result(self):
        return {"peak_process_tree_rss_bytes": self.peak_rss,
                "peak_device_vram_bytes": self.peak_gpu, "sample_interval_s": self.interval,
                "samples": self.samples, "gpu_error": self.gpu_error, "rss_error": self.rss_error,
                "ollama_included": len(self.roots) == 2,
                "ram_method": "sum RSS, Python and Ollama trees; shared pages may be counted twice",
                "vram_method": "device-wide memory.used via nvidia-smi; includes other device users"}
