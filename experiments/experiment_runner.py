import os
import sys
import json
import time
import numpy as np
from typing import Dict, Any, Optional, Type

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import D4RLDataset, SequenceDataset
from data.downloader import download_d4rl_dataset
from algorithms.base import BaseTrainer
from evaluation.evaluator import OfflineEvaluator


ALGORITHM_REGISTRY: Dict[str, Type[BaseTrainer]] = {}


def register_algorithm(name: str):
    def decorator(cls):
        ALGORITHM_REGISTRY[name] = cls
        return cls
    return decorator


def _get_trainer_class(algorithm_name: str) -> Type[BaseTrainer]:
    if algorithm_name in ALGORITHM_REGISTRY:
        return ALGORITHM_REGISTRY[algorithm_name]

    name = algorithm_name.lower()
    if name == "bc":
        from algorithms.offline_rl.bc import BCTrainer
        return BCTrainer
    elif name == "cql":
        from algorithms.offline_rl.cql import CQLTrainer
        return CQLTrainer
    elif name == "iql":
        from algorithms.offline_rl.iql import IQLTrainer
        return IQLTrainer
    elif name in ("td3bc", "td3+bc"):
        from algorithms.offline_rl.td3bc import TD3BCTrainer
        return TD3BCTrainer
    elif name in ("dt", "decision_transformer"):
        from algorithms.sequence_models.decision_transformer import DecisionTransformerTrainer
        return DecisionTransformerTrainer
    elif name in ("tt", "trajectory_transformer"):
        from algorithms.sequence_models.trajectory_transformer import TrajectoryTransformerTrainer
        return TrajectoryTransformerTrainer
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}. Available: {list(ALGORITHM_REGISTRY.keys()) + ['bc','cql','iql','td3bc','dt','tt']}")


class ExperimentRunner:
    def __init__(
        self,
        experiment_name: str,
        dataset_name: str,
        algorithm_name: str,
        algorithm_config: Dict[str, Any],
        train_config: Dict[str, Any],
        data_dir: str = "data/raw",
        results_dir: str = "results",
        seed: int = 42,
        use_sequence_dataset: bool = False,
    ):
        self.experiment_name = experiment_name
        self.dataset_name = dataset_name
        self.algorithm_name = algorithm_name
        self.algorithm_config = algorithm_config
        self.train_config = train_config
        self.results_dir = results_dir
        self.seed = seed
        self.use_sequence_dataset = use_sequence_dataset

        np.random.seed(seed)
        import tensorflow as tf
        tf.random.set_seed(seed)

        os.makedirs(os.path.join(results_dir, "logs"), exist_ok=True)
        os.makedirs(os.path.join(results_dir, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(results_dir, "plots"), exist_ok=True)

        hdf5_path = os.path.join(data_dir, f"{dataset_name}.hdf5")
        if not os.path.exists(hdf5_path):
            print(f"[Runner] Dataset not found locally. Downloading {dataset_name}...")
            hdf5_path = download_d4rl_dataset(dataset_name, data_dir)

        env_name = dataset_name.split("-")[0]

        if use_sequence_dataset:
            self.dataset = SequenceDataset(
                hdf5_path=hdf5_path,
                dataset_name=dataset_name,
                seq_len=algorithm_config.get("seq_len", 20),
                gamma=algorithm_config.get("gamma", 1.0),
                normalize_obs=algorithm_config.get("normalize_obs", True),
                normalize_reward=algorithm_config.get("normalize_reward", True),
            )
            self.raw_dataset = D4RLDataset(
                hdf5_path=hdf5_path,
                dataset_name=dataset_name,
                normalize_obs=algorithm_config.get("normalize_obs", True),
            )
        else:
            self.dataset = D4RLDataset(
                hdf5_path=hdf5_path,
                dataset_name=dataset_name,
                normalize_obs=algorithm_config.get("normalize_obs", True),
                reward_scale=algorithm_config.get("reward_scale", 1.0),
            )
            self.raw_dataset = self.dataset

        algorithm_config["algorithm_name"] = algorithm_name
        self.trainer_class = _get_trainer_class(algorithm_name)
        self.trainer = self.trainer_class(
            config=algorithm_config,
            dataset=self.dataset,
            log_dir=os.path.join(results_dir, "logs"),
            checkpoint_dir=os.path.join(results_dir, "checkpoints"),
        )

        normalize_obs = algorithm_config.get("normalize_obs", True)
        reward_mean = self.dataset.reward_mean if hasattr(self.dataset, "reward_mean") else 0.0
        reward_std = self.dataset.reward_std if hasattr(self.dataset, "reward_std") else 1.0
        rtg_scale = self.dataset.rtg_scale if hasattr(self.dataset, "rtg_scale") else 1.0
        self.evaluator = OfflineEvaluator(
            env_name=env_name,
            dataset_data=self.raw_dataset.data,
            n_eval_episodes=train_config.get("n_eval_episodes", 10),
            use_mujoco=train_config.get("use_mujoco", True),
            obs_mean=self.raw_dataset.obs_mean if normalize_obs else None,
            obs_std=self.raw_dataset.obs_std if normalize_obs else None,
            reward_mean=reward_mean if self.use_sequence_dataset else 0.0,
            reward_std=reward_std if self.use_sequence_dataset else 1.0,
            rtg_scale=rtg_scale if self.use_sequence_dataset else 1.0,
        )

        self.results: Dict[str, Any] = {
            "experiment_name": experiment_name,
            "dataset_name": dataset_name,
            "algorithm_name": algorithm_name,
            "seed": seed,
            "config": algorithm_config,
        }

    def run(self) -> Dict[str, Any]:
        print(f"\n{'#'*60}")
        print(f"Experiment: {self.experiment_name}")
        print(f"Algorithm: {self.algorithm_name} | Dataset: {self.dataset_name}")
        print(f"{'#'*60}")

        n_steps = self.train_config.get("n_steps", 10000)
        batch_size = self.train_config.get("batch_size", 256)
        eval_every = self.train_config.get("eval_every", 2000)
        save_every = self.train_config.get("save_every", 5000)
        target_return = self.train_config.get("target_return", 3600.0)

        if self.use_sequence_dataset and hasattr(self.dataset, "rtg_scale"):
            eval_target = 1.0
            print(f"[Runner] Sequence model target_return = 1.0 (normalized by rtg_scale={self.dataset.rtg_scale:.1f})")
        else:
            eval_target = target_return

        def eval_fn(trainer, step):
            return self.evaluator.evaluate(trainer, target_return=eval_target)

        start_time = time.time()
        self.trainer.train(
            n_steps=n_steps,
            batch_size=batch_size,
            eval_every=eval_every,
            save_every=save_every,
            eval_fn=eval_fn,
        )
        train_time = time.time() - start_time

        print(f"\n[Runner] Final evaluation...")
        final_eval = self.evaluator.evaluate(self.trainer, target_return=eval_target)

        self.results.update({
            "train_time_seconds": train_time,
            "final_eval": final_eval,
            "eval_history": self.trainer.eval_history,
            "train_metrics_summary": self.trainer.get_train_metrics_summary(),
        })

        results_path = os.path.join(
            self.results_dir, "logs", f"{self.experiment_name}_{self.algorithm_name}_results.json"
        )
        with open(results_path, "w") as f:
            json.dump(self.results, f, indent=2)

        print(f"\n[Runner] Results saved to {results_path}")
        print(f"[Runner] Final normalized score: {final_eval['normalized_score']:.2f}")
        return self.results
