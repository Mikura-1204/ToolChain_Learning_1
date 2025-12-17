# Perf_Analyze.py
# -*- coding: utf-8 -*-
import os
import json
import csv
import time
from typing import Dict, Any, List, Optional, Tuple

import torch
import torch.nn as nn


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_json(path: str, obj: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_csv(path: str, row: Dict[str, Any], header: Optional[List[str]] = None):
    exists = os.path.exists(path)
    fieldnames = header if header is not None else list(row.keys())
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _percentile(sorted_vals: List[float], q: float) -> float:
    """q in [0, 100]"""
    if not sorted_vals:
        return float("nan")
    if q <= 0:
        return sorted_vals[0]
    if q >= 100:
        return sorted_vals[-1]
    k = (len(sorted_vals) - 1) * (q / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


class PerfAnalyzer:
    """
    用途：
      - 三种上下文对比：eval_only / no_grad / inference_mode
      - CUDA Event 计时（可选；若为 CPU 则用 perf_counter）
      - 输出 avg/p50/p90/p99 latency、throughput、peak mem
      - 保存 CSV/JSON + 可选 profiler trace
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        out_dir: str,
        epoch: int,
        num_warmup: int = 30,
        num_iters: int = 200,
        do_profiler: bool = True,
        profiler_active_steps: int = 20,
        profiler_warmup_steps: int = 5,
    ):
        self.model = model
        self.device = device
        self.out_dir = out_dir
        self.epoch = epoch

        self.num_warmup = num_warmup
        self.num_iters = num_iters

        self.do_profiler = do_profiler
        self.profiler_active_steps = profiler_active_steps
        self.profiler_warmup_steps = profiler_warmup_steps

        ensure_dir(self.out_dir)

    @staticmethod
    def _pick_ctx(mode: str):
        if mode == "eval_only":
            return torch.enable_grad()       # 会构建计算图（对比用）
        if mode == "no_grad":
            return torch.no_grad()
        if mode == "inference_mode":
            return torch.inference_mode()
        raise ValueError(f"Unknown mode: {mode}")

    def _infinite_iter(self, loader):
        while True:
            for batch in loader:
                yield batch

    @torch.no_grad()
    def _accuracy_only(self, loader) -> float:
        """只做准确率（推理/对比用），不计时。"""
        self.model.eval()
        correct, total = 0, 0
        for x, y in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            logits = self.model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
        return 100.0 * correct / max(total, 1)

    def _benchmark_one_mode(
        self,
        loader,
        mode: str,
        use_cuda_events: bool = True,
    ) -> Dict[str, Any]:
        """
        对某个 mode 做 benchmark：
          - 用 loader 的 batch 来跑（避免随机数据与真实数据不一致）
          - 计时：CUDA -> Event；CPU -> perf_counter
        """
        self.model.eval()

        # reset GPU mem stats
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.empty_cache()

        ctx = self._pick_ctx(mode)

        # 无限迭代器，保证迭代次数够
        data_iter = self._infinite_iter(loader)

        # warmup
        with ctx:
            for _ in range(self.num_warmup):
                x, _ = next(data_iter)
                x = x.to(self.device, non_blocking=True)
                _ = self.model(x)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        latency_ms_list: List[float] = []
        total_samples = 0

        # timed iterations
        if self.device.type == "cuda" and use_cuda_events:
            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)

            with ctx:
                for _ in range(self.num_iters):
                    x, _ = next(data_iter)
                    x = x.to(self.device, non_blocking=True)
                    bs = x.size(0)
                    total_samples += bs

                    starter.record()
                    _ = self.model(x)
                    ender.record()

                    torch.cuda.synchronize(self.device)
                    latency_ms_list.append(float(starter.elapsed_time(ender)))
        else:
            # CPU or fallback timing
            with ctx:
                for _ in range(self.num_iters):
                    x, _ = next(data_iter)
                    x = x.to(self.device, non_blocking=True)
                    bs = x.size(0)
                    total_samples += bs

                    t0 = time.perf_counter()
                    _ = self.model(x)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    t1 = time.perf_counter()
                    latency_ms_list.append((t1 - t0) * 1000.0)

        latency_sorted = sorted(latency_ms_list)
        avg_ms = sum(latency_ms_list) / max(len(latency_ms_list), 1)
        p50 = _percentile(latency_sorted, 50)
        p90 = _percentile(latency_sorted, 90)
        p99 = _percentile(latency_sorted, 99)

        total_time_s = sum(latency_ms_list) / 1000.0
        throughput = total_samples / max(total_time_s, 1e-12)

        peak_mem_mb = 0.0
        if self.device.type == "cuda":
            peak_mem_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)

        # 注意：这里的 time_per_sample_ms 是按 “总 samples / 总耗时” 算的（更稳定）
        time_per_sample_ms = (total_time_s / max(total_samples, 1)) * 1000.0

        return {
            "epoch": self.epoch,
            "mode": mode,
            "avg_latency_ms_per_batch": avg_ms,
            "p50_latency_ms_per_batch": p50,
            "p90_latency_ms_per_batch": p90,
            "p99_latency_ms_per_batch": p99,
            "throughput_samples_s": throughput,
            "total_time_s": total_time_s,
            "total_samples": int(total_samples),
            "time_per_sample_ms": float(time_per_sample_ms),
            "peak_memory_mb": float(peak_mem_mb),
            "device": str(self.device),
            "latency_ms_list": latency_ms_list,  # 仅用于保存曲线数据
        }

    def _run_profiler_trace(self, loader, mode: str):
        """
        生成 profiler trace（TensorBoard）
        """
        trace_dir = os.path.join(self.out_dir, f"trace_epoch{self.epoch}_{mode}")
        ensure_dir(trace_dir)

        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)

        self.model.eval()
        ctx = self._pick_ctx(mode)
        data_iter = self._infinite_iter(loader)

        prof = torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(
                wait=0,
                warmup=self.profiler_warmup_steps,
                active=self.profiler_active_steps,
                repeat=1,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        )

        with ctx:
            with prof:
                for _ in range(self.profiler_warmup_steps + self.profiler_active_steps):
                    x, _ = next(data_iter)
                    x = x.to(self.device, non_blocking=True)
                    _ = self.model(x)
                    prof.step()

        print(f"\n[profiler] Trace saved: {trace_dir}")
        try:
            # 打印 Top kernels/ops（CUDA 优先）
            if self.device.type == "cuda":
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
            else:
                print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
        except Exception:
            pass

        return trace_dir

    def run_modes_compare(
        self,
        loader,
        modes: Optional[List[str]] = None,
        save_prefix: str = "infer_comparison",
        profiler_mode: str = "inference_mode",
    ) -> List[Dict[str, Any]]:
        """
        跑三种推理上下文对比，并保存：
          - CSV：{save_prefix}.csv（会追加）
          - JSON：每个 mode 的 summary + latency list
          - profiler trace：可选，只对 profiler_mode 跑一次
        """
        if modes is None:
            modes = ["eval_only", "no_grad", "inference_mode"]

        results: List[Dict[str, Any]] = []

        # 先评估 Accuracy（一次即可，避免每个 mode 都跑完整集导致很慢）
        # 但为了和你原来的输出对齐，我们仍然在每个 mode 的 summary 里写 accuracy（统一同一个值）
        acc = self._accuracy_only(loader)

        for mode in modes:
            print(f"\n{'='*50}")
            print(f"Running inference mode: {mode}")
            print(f"{'='*50}")

            bench = self._benchmark_one_mode(loader, mode, use_cuda_events=True)
            bench["accuracy"] = float(acc)

            # 打印单模式摘要（对齐你的风格，同时更丰富）
            print(f"\n=> [{mode}] Summary:")
            print(f"   Accuracy:             {bench['accuracy']:.2f}%")
            print(f"   Total Time:           {bench['total_time_s']:.4f} s")
            print(f"   Time/Sample:          {bench['time_per_sample_ms']:.4f} ms")
            print(f"   Avg Latency/Batch:    {bench['avg_latency_ms_per_batch']:.4f} ms")
            print(f"   P50/P90/P99 (Batch):  {bench['p50_latency_ms_per_batch']:.4f} / {bench['p90_latency_ms_per_batch']:.4f} / {bench['p99_latency_ms_per_batch']:.4f} ms")
            print(f"   Throughput:           {bench['throughput_samples_s']:.2f} samples/s")
            print(f"   Peak GPU Memory:      {bench['peak_memory_mb']:.2f} MB")

            results.append(bench)

            # 保存每个 mode 的 JSON（summary + latency）
            json_path = os.path.join(self.out_dir, f"epoch{self.epoch}_{mode}_summary.json")
            save_json(json_path, {k: v for k, v in bench.items() if k != "latency_ms_list"})

            latency_path = os.path.join(self.out_dir, f"epoch{self.epoch}_{mode}_latency_ms.json")
            save_json(latency_path, {"latency_ms_list": bench["latency_ms_list"]})

        # 打印对比表格
        print(f"\n{'='*70}")
        print(f"INFERENCE MODE COMPARISON (Epoch {self.epoch})")
        print(f"{'='*70}")
        print(f"{'Mode':<18} {'Acc (%)':<10} {'Time/Sample (ms)':<18} {'Throughput':<14} {'Peak Mem (MB)':<12}")
        print("-" * 70)
        for r in results:
            print(
                f"{r['mode']:<18} "
                f"{r['accuracy']:<10.2f} "
                f"{r['time_per_sample_ms']:<18.4f} "
                f"{r['throughput_samples_s']:<14.2f} "
                f"{r['peak_memory_mb']:<12.2f}"
            )

        # 保存 CSV（汇总行；会追加）
        csv_path = os.path.join(self.out_dir, f"{save_prefix}.csv")
        for r in results:
            row = {k: v for k, v in r.items() if k != "latency_ms_list"}
            append_csv(csv_path, row, header=list(row.keys()))
        print(f"\n Results saved to: {csv_path}")

        # profiler（只跑一次，避免每个 mode 都很慢）
        if self.do_profiler and profiler_mode in modes:
            self._run_profiler_trace(loader, profiler_mode)
            print("打开方式喵：tensorboard --logdir <你的out_dir>")

        # 返回结构对齐你原来的 infer_epoch：epoch/mode/accuracy/total_time/...
        # 这里给你做一份“兼容旧字段”的 results，方便后续 run() 不改逻辑
        compat_results: List[Dict[str, Any]] = []
        for r in results:
            compat_results.append({
                "epoch": r["epoch"],
                "mode": r["mode"],
                "accuracy": round(r["accuracy"], 4),
                "total_time_sec": round(r["total_time_s"], 4),
                "time_per_sample_ms": round(r["time_per_sample_ms"], 4),
                "peak_memory_mb": round(r["peak_memory_mb"], 2),
                "num_samples": r["total_samples"],
                "device": r["device"],
                # 你若想也存这些更细的字段，可加上：
                "avg_latency_ms_per_batch": round(r["avg_latency_ms_per_batch"], 4),
                "p50_latency_ms_per_batch": round(r["p50_latency_ms_per_batch"], 4),
                "p90_latency_ms_per_batch": round(r["p90_latency_ms_per_batch"], 4),
                "p99_latency_ms_per_batch": round(r["p99_latency_ms_per_batch"], 4),
                "throughput_samples_s": round(r["throughput_samples_s"], 2),
            })

        return compat_results
