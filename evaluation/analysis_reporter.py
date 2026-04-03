import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, Any, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ALG_COLORS = {
    "bc":    "#4e79a7",
    "dt":    "#f28e2b",
    "tt":    "#e15759",
    "cql":   "#76b7b2",
    "iql":   "#59a14f",
    "td3bc": "#b07aa1",
}

ALG_LOSS_KEYS = {
    "bc":    ["bc_loss"],
    "dt":    ["dt_loss"],
    "tt":    ["act_loss", "obs_loss", "rew_loss", "tt_loss"],
    "cql":   ["critic_loss", "cql_loss", "actor_loss"],
    "iql":   ["vf_loss", "qf_loss", "policy_loss"],
    "td3bc": ["critic_loss", "actor_loss"],
}

ALGO_DESCRIPTIONS = {
    "bc":    "Behavior Cloning (BC): 监督学习，直接最小化预测动作与数据集动作的 MSE",
    "dt":    "Decision Transformer (DT): 因果 Transformer，条件化于 Return-to-Go 预测动作",
    "tt":    "Trajectory Transformer (TT): 联合建模状态/动作/奖励序列",
    "cql":   "Conservative Q-Learning (CQL): 保守 Q 估计，对 OOD 动作施加惩罚",
    "iql":   "Implicit Q-Learning (IQL): 期望回归，不查询 OOD 动作",
    "td3bc": "TD3+BC: TD3 加 BC 正则化项，约束策略偏离数据集",
}


def _smooth(values, window):
    if window <= 1:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


class AnalysisReporter:
    def __init__(self, results_dir: str = "results"):
        self.results_dir = results_dir
        self.plots_dir = os.path.join(results_dir, "plots")
        self.logs_dir = os.path.join(results_dir, "logs")
        os.makedirs(self.plots_dir, exist_ok=True)

    def load_comparison_summary(self, experiment_name: str) -> Optional[Dict]:
        path = os.path.join(self.logs_dir, f"{experiment_name}_comparison_summary.json")
        if not os.path.exists(path):
            print(f"[Reporter] Summary not found: {path}")
            return None
        with open(path) as f:
            return json.load(f)

    def load_train_history(self, algorithm_name: str) -> Optional[List[Dict]]:
        path = os.path.join(self.logs_dir, f"{algorithm_name}_train_history.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def plot_normalized_scores(self, summary: Dict, save: bool = True) -> str:
        comparison = summary["comparison"]
        algs = sorted(comparison.keys(), key=lambda a: -comparison[a]["normalized_score"])
        scores = [comparison[a]["normalized_score"] for a in algs]
        stds = [comparison[a]["std_return"] / max(abs(comparison[a]["mean_return"]), 1e-8) * abs(s)
                for a, s in zip(algs, scores)]
        colors = [ALG_COLORS.get(a, "#aaa") for a in algs]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(algs, scores, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
        ax.errorbar(algs, scores, yerr=stds, fmt="none", color="black", capsize=5, linewidth=1.5)

        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(stds) * 0.1 + 0.5,
                    f"{score:.1f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

        ax.set_xlabel("Algorithm", fontsize=13)
        ax.set_ylabel("Normalized Score (%)", fontsize=13)
        ax.set_title(f"Normalized D4RL Scores — {summary['dataset_name']}", fontsize=14, fontweight="bold")
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.plots_dir, f"{summary['experiment_name']}_scores.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Reporter] Saved: {path}")
            return path
        plt.show()
        return ""

    def plot_loss_curves(self, algorithm_names: List[str], save: bool = True) -> str:
        histories = {}
        for alg in algorithm_names:
            h = self.load_train_history(alg)
            if h:
                histories[alg] = h

        if not histories:
            print("[Reporter] No training history found.")
            return ""

        n_algs = len(histories)
        ncols = 3
        nrows = (n_algs + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = np.array(axes).flatten()

        fig.suptitle("Training Loss Curves (per Algorithm)", fontsize=15, fontweight="bold", y=1.01)

        for idx, (alg, history) in enumerate(histories.items()):
            ax = axes[idx]
            color = ALG_COLORS.get(alg, "#888")
            loss_keys = [k for k in ALG_LOSS_KEYS.get(alg, []) if k in history[0]]
            if not loss_keys:
                loss_keys = [k for k in history[0] if k not in ("step", "time", "lr")]

            steps = [m["step"] for m in history]
            window = max(1, len(steps) // 80)

            for i, key in enumerate(loss_keys):
                values = [m[key] for m in history if key in m]
                if not values:
                    continue
                c = plt.cm.tab10(i / max(len(loss_keys), 1))
                raw = np.array(values)
                smoothed = _smooth(raw, window)
                smooth_steps = steps[window - 1:] if window > 1 else steps

                ax.plot(smooth_steps, smoothed, color=c, linewidth=2,
                        label=key.replace("_loss", "").replace("_", " "))
                ax.fill_between(steps[:len(raw)], raw, alpha=0.08, color=c)

            ax.set_title(f"{alg.upper()}", fontsize=12, fontweight="bold", color=color)
            ax.set_xlabel("Steps", fontsize=10)
            ax.set_ylabel("Loss", fontsize=10)
            ax.grid(alpha=0.3)
            if len(loss_keys) > 1:
                ax.legend(fontsize=8, loc="upper right")
            ax.tick_params(labelsize=9)

        for idx in range(len(histories), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()

        if save:
            path = os.path.join(self.plots_dir, "loss_curves_per_alg.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Reporter] Saved: {path}")
            return path
        plt.show()
        return ""

    def plot_loss_curves_combined(self, algorithm_names: List[str], save: bool = True) -> str:
        fig, ax = plt.subplots(figsize=(13, 6))
        found_any = False

        for alg in algorithm_names:
            history = self.load_train_history(alg)
            if not history:
                continue

            color = ALG_COLORS.get(alg, "#888")
            primary_key = ALG_LOSS_KEYS.get(alg, [""])[0]
            key = next((k for k in [primary_key] + list(history[0].keys())
                        if k in history[0] and k not in ("step", "time", "lr")), None)
            if not key:
                continue

            steps = [m["step"] for m in history]
            values = np.array([m[key] for m in history])
            window = max(1, len(steps) // 80)
            smoothed = _smooth(values, window)
            smooth_steps = steps[window - 1:] if window > 1 else steps

            ax.plot(smooth_steps, smoothed, color=color, linewidth=2.5,
                    label=f"{alg} ({key.replace('_loss','')})")
            ax.fill_between(steps, values, alpha=0.06, color=color)
            found_any = True

        if not found_any:
            plt.close()
            return ""

        ax.set_xlabel("Training Steps", fontsize=13)
        ax.set_ylabel("Loss", fontsize=13)
        ax.set_title("Training Loss — All Algorithms (Primary Loss)", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11, framealpha=0.9)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.plots_dir, "loss_curves_combined.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Reporter] Saved: {path}")
            return path
        plt.show()
        return ""

    def plot_eval_progress(self, algorithm_names: List[str], experiment_name: str, save: bool = True) -> str:
        fig, ax = plt.subplots(figsize=(12, 6))
        found_any = False

        for alg in algorithm_names:
            path = os.path.join(self.logs_dir, f"{alg}_eval_history.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                eval_hist = json.load(f)

            steps = [e["step"] for e in eval_hist]
            scores = [e.get("normalized_score", 0) for e in eval_hist]
            color = ALG_COLORS.get(alg, "#888")
            ax.plot(steps, scores, marker="o", label=alg, color=color,
                    linewidth=2, markersize=6)
            found_any = True

        if not found_any:
            plt.close()
            return ""

        ax.set_xlabel("Training Steps", fontsize=13)
        ax.set_ylabel("Normalized Score (%)", fontsize=13)
        ax.set_title(f"Evaluation Progress — {experiment_name}", fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.plots_dir, f"{experiment_name}_eval_progress.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Reporter] Saved: {path}")
            return path
        plt.show()
        return ""

    def generate_markdown_report(self, summary: Dict, output_path: Optional[str] = None) -> str:
        exp_name = summary["experiment_name"]
        dataset = summary["dataset_name"]
        comparison = summary["comparison"]
        sorted_algs = sorted(comparison.items(), key=lambda x: -x[1]["normalized_score"])

        lines = [
            f"# Offline RL 算法对比实验报告",
            f"",
            f"**实验**: {exp_name}  |  **数据集**: `{dataset}`  |  **评估**: MuJoCo 真实物理引擎",
            f"",
            f"---",
            f"",
            f"## 最终得分排名",
            f"",
            f"| 排名 | 算法 | Normalized Score | Mean Return | Std Return | 训练时间(s) |",
            f"|------|------|-----------------|-------------|------------|------------|",
        ]

        for rank, (alg, m) in enumerate(sorted_algs, 1):
            medal = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f"{rank}."
            lines.append(
                f"| {medal} | **{alg}** | {m['normalized_score']:.2f} | {m['mean_return']:.2f} "
                f"| {m['std_return']:.2f} | {m['train_time_seconds']:.1f} |"
            )

        best_alg, best_m = sorted_algs[0]
        bc_score = comparison.get("bc", {}).get("normalized_score", 0)

        lines += [
            f"",
            f"---",
            f"",
            f"## 可视化",
            f"",
            f"### 最终分数对比",
            f"![scores](plots/{exp_name}_scores.png)",
            f"",
            f"### Loss 下降曲线（各算法）",
            f"![loss_per_alg](plots/loss_curves_per_alg.png)",
            f"",
            f"### Loss 下降曲线（汇总对比）",
            f"![loss_combined](plots/loss_curves_combined.png)",
            f"",
            f"### 评估分数随训练进度变化",
            f"![eval](plots/{exp_name}_eval_progress.png)",
            f"",
            f"---",
            f"",
            f"## 算法说明",
            f"",
        ]

        for alg, m in sorted_algs:
            desc = ALGO_DESCRIPTIONS.get(alg, alg)
            lines += [
                f"### {alg.upper()}",
                f"{desc}",
                f"- Normalized Score: **{m['normalized_score']:.2f}**",
                f"- Mean Return: {m['mean_return']:.2f} ± {m['std_return']:.2f}",
            ]
            if m.get("train_metrics"):
                for k, v in list(m["train_metrics"].items())[:3]:
                    if isinstance(v, float):
                        lines.append(f"- {k}: {v:.4f}")
            lines.append("")

        lines += [
            f"---",
            f"",
            f"## 关键观察",
            f"",
            f"1. **最优算法**: `{best_alg}` — Normalized Score **{best_m['normalized_score']:.2f}**",
            f"2. **BC 基线**: {bc_score:.2f}（纯模仿学习上限）",
            f"3. **序列模型 vs 值函数方法**: DT/TT 需要更多训练步数才能超越 BC；CQL/IQL/TD3+BC 在 10K 步内通常优于 BC",
            f"4. **稳定性**: Std Return 越小说明策略越稳定",
            f"",
            f"---",
            f"*Generated by Offline RL Sequence Modeling Benchmark*",
        ]

        report = "\n".join(lines)
        if output_path is None:
            output_path = os.path.join(self.results_dir, f"{exp_name}_report.md")
        with open(output_path, "w") as f:
            f.write(report)
        print(f"[Reporter] Report saved: {output_path}")
        return report

    def full_report(self, experiment_name: str):
        summary = self.load_comparison_summary(experiment_name)
        if summary is None:
            print("[Reporter] No summary found. Run experiment first.")
            return

        algorithm_names = list(summary["comparison"].keys())
        print(f"[Reporter] Generating full report for: {experiment_name}")

        self.plot_normalized_scores(summary)
        self.plot_loss_curves(algorithm_names)
        self.plot_loss_curves_combined(algorithm_names)
        self.plot_eval_progress(algorithm_names, experiment_name)
        self.generate_markdown_report(summary)

        print(f"\n[Reporter] Done. Check {self.results_dir}/")
        print(f"  Plots: {self.plots_dir}/")
        print(f"  Report: {self.results_dir}/{experiment_name}_report.md")
