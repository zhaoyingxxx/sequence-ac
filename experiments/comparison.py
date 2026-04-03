import os
import sys
import json
import time
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.experiment_runner import ExperimentRunner


SEQUENCE_ALGORITHMS = {"dt", "decision_transformer", "tt", "trajectory_transformer"}


class ComparisonExperiment:
    def __init__(
        self,
        experiment_name: str,
        dataset_name: str,
        algorithms: List[Dict[str, Any]],
        train_config: Dict[str, Any],
        data_dir: str = "data/raw",
        results_dir: str = "results",
        seed: int = 42,
    ):
        self.experiment_name = experiment_name
        self.dataset_name = dataset_name
        self.algorithms = algorithms
        self.train_config = train_config
        self.results_dir = results_dir
        self.seed = seed
        self.all_results: List[Dict] = []

    def run(self) -> Dict[str, Any]:
        print(f"\n{'='*70}")
        print(f"Comparison Experiment: {self.experiment_name}")
        print(f"Dataset: {self.dataset_name}")
        print(f"Algorithms: {[a['name'] for a in self.algorithms]}")
        print(f"{'='*70}")

        for alg_config in self.algorithms:
            alg_name = alg_config["name"]
            config = alg_config.get("config", {})
            use_seq = alg_name.lower() in SEQUENCE_ALGORITHMS

            runner = ExperimentRunner(
                experiment_name=self.experiment_name,
                dataset_name=self.dataset_name,
                algorithm_name=alg_name,
                algorithm_config=config,
                train_config=self.train_config,
                data_dir="data/raw",
                results_dir=self.results_dir,
                seed=self.seed,
                use_sequence_dataset=use_seq,
            )
            result = runner.run()
            self.all_results.append(result)

        summary = self._build_summary()
        summary_path = os.path.join(self.results_dir, "logs", f"{self.experiment_name}_comparison_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        self._print_comparison_table(summary)
        return summary

    def _build_summary(self) -> Dict[str, Any]:
        comparison = {}
        for result in self.all_results:
            alg = result["algorithm_name"]
            comparison[alg] = {
                "normalized_score": result["final_eval"]["normalized_score"],
                "mean_return": result["final_eval"]["mean_return"],
                "std_return": result["final_eval"]["std_return"],
                "train_time_seconds": result["train_time_seconds"],
                "train_metrics": result.get("train_metrics_summary", {}),
            }
        return {
            "experiment_name": self.experiment_name,
            "dataset_name": self.dataset_name,
            "comparison": comparison,
        }

    def _print_comparison_table(self, summary: Dict):
        print(f"\n{'='*70}")
        print(f"COMPARISON RESULTS: {self.experiment_name}")
        print(f"Dataset: {self.dataset_name}")
        print(f"{'='*70}")
        print(f"{'Algorithm':<25} {'Norm Score':>12} {'Mean Return':>14} {'Std Return':>12} {'Time(s)':>10}")
        print(f"{'-'*70}")
        comparison = summary["comparison"]
        for alg, metrics in sorted(comparison.items(), key=lambda x: -x[1]["normalized_score"]):
            print(
                f"{alg:<25} {metrics['normalized_score']:>12.2f} "
                f"{metrics['mean_return']:>14.2f} {metrics['std_return']:>12.2f} "
                f"{metrics['train_time_seconds']:>10.1f}"
            )
        print(f"{'='*70}\n")
