#!/usr/bin/env python3
"""
实时监控 Offline RL 实验进度
用法: python3 scripts/monitor.py
"""
import os
import sys
import time
import json
import re

LOG_PATH = "results/logs/run_full.log"
LOGS_DIR = "results/logs"
ALGORITHMS = ["bc", "dt", "tt", "cql", "iql", "td3bc"]


def clear_screen():
    os.system("clear")


def read_log_tail(n_bytes=8192):
    if not os.path.exists(LOG_PATH):
        return ""
    with open(LOG_PATH, "rb") as f:
        f.seek(max(0, os.path.getsize(LOG_PATH) - n_bytes))
        return f.read().decode("utf-8", errors="ignore")


def extract_tqdm_progress(tail: str):
    lines = tail.replace("\r", "\n").split("\n")
    for line in reversed(lines):
        m = re.search(r"(\w+):\s+(\d+)%.*?(\d+)/(\d+).*?\[(.+?)<(.+?),\s+([\d.]+)it/s", line)
        if m:
            return {
                "alg": m.group(1),
                "pct": int(m.group(2)),
                "current": int(m.group(3)),
                "total": int(m.group(4)),
                "elapsed": m.group(5),
                "remaining": m.group(6),
                "speed": float(m.group(7)),
            }
    return None


def get_completed_scores():
    scores = {}
    if not os.path.exists(LOG_PATH):
        return scores
    with open(LOG_PATH, "r", errors="ignore") as f:
        content = f.read()
    matches = re.findall(r"Final normalized score: ([\d.]+)", content)
    alg_matches = re.findall(r"^Algorithm: (\w+) \|", content, re.MULTILINE)
    for i, score in enumerate(matches):
        if i < len(alg_matches):
            scores[alg_matches[i]] = float(score)
    return scores


def get_eval_history(alg: str):
    evals = []
    content = open(LOG_PATH, "r", errors="ignore").read() if os.path.exists(LOG_PATH) else ""
    pattern = rf"Eval @ (\d+).*?normalized_score': ([\d.]+)"
    in_alg_section = False
    for line in content.split("\n"):
        if f"Algorithm: {alg} |" in line:
            in_alg_section = True
            evals = []
        elif "Algorithm:" in line and f"Algorithm: {alg} |" not in line:
            in_alg_section = False
        if in_alg_section:
            m = re.search(r"Eval @ (\d+).*?normalized_score': ([\d.]+)", line)
            if m:
                evals.append((int(m.group(1)), float(m.group(2))))
    return evals


def progress_bar(pct, width=30):
    filled = int(width * pct / 100)
    return "█" * filled + "░" * (width - filled)


def format_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s"


def main():
    start_wall = time.time()

    while True:
        clear_screen()
        now = time.time()
        elapsed_wall = now - start_wall

        print("=" * 62)
        print("  Offline RL 实验监控  |  hopper-medium-v2  |  20000步")
        print(f"  GPU: Apple M3 Pro Metal  |  已运行: {format_time(elapsed_wall)}")
        print("=" * 62)

        tail = read_log_tail()
        completed = get_completed_scores()
        progress = extract_tqdm_progress(tail)
        gpu_active = "[GPU] Using Metal GPU" in (open(LOG_PATH).read() if os.path.exists(LOG_PATH) else "")

        print(f"\n  设备: {'🟢 Metal GPU' if gpu_active else '🔴 CPU'}\n")
        print(f"  {'算法':<10} {'状态':<12} {'Score':>8}  {'评估历史'}")
        print(f"  {'-'*58}")

        for alg in ALGORITHMS:
            if alg in completed:
                score = completed[alg]
                evals = get_eval_history(alg)
                eval_str = " → ".join([f"{s:.1f}" for _, s in evals[-3:]]) if evals else ""
                print(f"  {alg:<10} {'✅ 完成':<12} {score:>8.2f}  {eval_str}")
            elif progress and progress["alg"] == alg:
                pct = progress["pct"]
                bar = progress_bar(pct, 20)
                spd = progress["speed"]
                rem = progress["remaining"]
                print(f"  {alg:<10} 🔄 训练中      {pct:>5.1f}%  [{bar}] {spd:.1f}it/s  剩余{rem}")
            elif len(completed) < ALGORITHMS.index(alg):
                print(f"  {alg:<10} ⏳ 等待中")
            else:
                print(f"  {alg:<10} ⏳ 等待中")

        print(f"\n  {'─'*58}")
        print(f"  完成进度: {len(completed)}/{len(ALGORITHMS)} 个算法")

        if completed:
            best_alg = max(completed, key=completed.get)
            best_score = completed[best_alg]
            print(f"  当前最优: {best_alg} = {best_score:.2f}")

        if len(completed) == len(ALGORITHMS):
            print("\n  🎉 所有算法训练完成！")
            print("  运行以下命令生成分析报告:")
            print("  PYTHONPATH=$(pwd) .venv/bin/python3 run_experiment.py --report hopper_medium_comparison")
            break

        print(f"\n  日志: {LOG_PATH}")
        print(f"  刷新间隔: 10秒  |  Ctrl+C 退出监控")
        sys.stdout.flush()
        time.sleep(10)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n监控已退出，实验继续在后台运行。")
