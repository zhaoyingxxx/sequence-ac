#!/usr/bin/env python3
"""
Main entry point for offline RL comparison experiments.

Usage:
    python run_experiment.py --config configs/quick_test.yaml --experiment quick_test
    python run_experiment.py --config configs/hopper_medium_comparison.yaml --experiment hopper_comparison
    python run_experiment.py --algorithm dt --dataset hopper-medium-v2 --steps 10000
    python run_experiment.py --report quick_test
"""
import os
import sys
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_yaml_config(path: str) -> dict:
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        import re, ast
        with open(path) as f:
            content = f.read()
        content = re.sub(r"#.*$", "", content, flags=re.MULTILINE)
        content = re.sub(r"true", "True", content)
        content = re.sub(r"false", "False", content)
        content = re.sub(r"null", "None", content)

        result = {}
        current_exp = None
        lines = content.split("\n")
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
        return {}


def run_from_config(config_path: str, experiment_key: str = None):
    try:
        import yaml
        with open(config_path) as f:
            full_config = yaml.safe_load(f)
    except ImportError:
        print("[Error] PyYAML not installed. Install with: pip install pyyaml --break-system-packages")
        sys.exit(1)

    if experiment_key is None:
        experiment_key = list(full_config.keys())[0]

    exp_config = full_config[experiment_key]
    dataset_name = exp_config["dataset_name"]
    train_config = exp_config["train_config"]
    algorithms = exp_config["algorithms"]

    from experiments.comparison import ComparisonExperiment
    comp = ComparisonExperiment(
        experiment_name=experiment_key,
        dataset_name=dataset_name,
        algorithms=algorithms,
        train_config=train_config,
    )
    summary = comp.run()

    from evaluation.analysis_reporter import AnalysisReporter
    reporter = AnalysisReporter()
    reporter.full_report(experiment_key)

    return summary


def run_single_algorithm(args):
    SEQUENCE_ALGORITHMS = {"dt", "decision_transformer", "tt", "trajectory_transformer"}
    use_seq = args.algorithm.lower() in SEQUENCE_ALGORITHMS

    ENV_DIMS = {
        "hopper": (11, 3),
        "halfcheetah": (17, 6),
        "walker2d": (17, 6),
        "ant": (27, 8),
    }
    env_name = args.dataset.split("-")[0]
    obs_dim, act_dim = ENV_DIMS.get(env_name, (11, 3))

    algorithm_config = {
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden_dims": [256, 256],
        "embed_dim": 128,
        "num_heads": 4,
        "num_layers": 3,
        "seq_len": 20,
        "lr": 1e-4 if use_seq else 3e-4,
        "dropout": 0.1,
        "max_timestep": 1000,
        "normalize_obs": True,
        "normalize_reward": use_seq,
        "gamma": 0.99,
        "tau": 0.005,
        "cql_alpha": 1.0,
        "iql_tau": 0.7,
        "beta": 3.0,
        "alpha": 2.5,
    }

    train_config = {
        "n_steps": args.steps,
        "batch_size": 256,
        "eval_every": max(args.steps // 5, 100),
        "save_every": args.steps,
        "n_eval_episodes": 5,
        "target_return": 3600.0,
    }

    from experiments.experiment_runner import ExperimentRunner
    runner = ExperimentRunner(
        experiment_name=f"{args.algorithm}_{args.dataset}",
        dataset_name=args.dataset,
        algorithm_name=args.algorithm,
        algorithm_config=algorithm_config,
        train_config=train_config,
        seed=args.seed,
        use_sequence_dataset=use_seq,
    )
    return runner.run()


def main():
    parser = argparse.ArgumentParser(description="Offline RL Sequence Modeling Benchmark")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--experiment", type=str, help="Experiment key in config (or name for report)")
    parser.add_argument("--algorithm", type=str, help="Single algorithm to run (bc/dt/tt/cql/iql/td3bc)")
    parser.add_argument("--dataset", type=str, default="hopper-medium-v2", help="D4RL dataset name")
    parser.add_argument("--steps", type=int, default=10000, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--report", type=str, help="Generate report for experiment name")
    parser.add_argument("--download", type=str, help="Download a dataset by name")
    args = parser.parse_args()

    if args.download:
        from data.downloader import download_d4rl_dataset
        download_d4rl_dataset(args.download)
        return

    if args.report:
        from evaluation.analysis_reporter import AnalysisReporter
        reporter = AnalysisReporter()
        reporter.full_report(args.report)
        return

    if args.config:
        run_from_config(args.config, args.experiment)
    elif args.algorithm:
        run_single_algorithm(args)
    else:
        print("Usage examples:")
        print("  python run_experiment.py --config configs/quick_test.yaml --experiment quick_test")
        print("  python run_experiment.py --algorithm dt --dataset hopper-medium-v2 --steps 5000")
        print("  python run_experiment.py --report quick_test")
        print("  python run_experiment.py --download hopper-medium-v2")


if __name__ == "__main__":
    main()
