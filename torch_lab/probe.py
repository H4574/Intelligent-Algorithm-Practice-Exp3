"""固定 FP32、单线程和相同的 32 张图片，连续记录进程 CPU 时间与实际经过时间。"""
import csv
import sys
import time
from datetime import datetime
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import load_model, test_dataset


@torch.inference_mode()
def main(check=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_model()
    if check:
        x = torch.zeros(32, 3, 32, 32)
    else:
        ds = test_dataset()
        x = torch.stack([ds[i][0] for i in range(32)]).contiguous()
    for _ in range(2 if check else 20):
        model(x)
    print("FP32 | 单线程 | 每批32张 | 每行表示约2秒内的平均每批耗时")
    print("经过秒数    实际毫秒    进程CPU毫秒    CPU时间/实际时间")
    rows = []
    start = time.perf_counter()
    for i in range(1 if check else 30):
        n = 0
        t = time.perf_counter()
        c = time.process_time()
        while time.perf_counter() - t < (0.2 if check else 2):
            model(x)
            n += 1
        cpu = time.process_time() - c
        end = time.perf_counter()
        wall = end - t
        rows.append([datetime.now().isoformat(), end-start, n, wall*1000/n, cpu*1000/n, cpu/wall])
        print(f"{end-start:7.1f} {wall*1000/n:12.2f} {cpu*1000/n:14.2f} {cpu/wall:15.1%}", flush=True)
    if not check:
        path = HERE / "runs" / datetime.now().strftime("probe_%Y%m%d_%H%M%S_%f.csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "elapsed_s", "batches", "wall_ms", "process_cpu_ms", "cpu_wall_ratio"])
            writer.writerows(rows)
        print("结果文件", path)


if __name__ == "__main__":
    main("--check" in sys.argv)
