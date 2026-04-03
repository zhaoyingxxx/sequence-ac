import os
import time
import json
import numpy as np
import tensorflow as tf
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from tqdm import tqdm


def _setup_gpu():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print(f"[GPU] Using Metal GPU: {gpus[0].name}")
            return '/GPU:0'
        except RuntimeError as e:
            print(f"[GPU] Setup failed: {e}")
    print("[GPU] No GPU found, using CPU")
    return '/CPU:0'


_DEVICE = _setup_gpu()


class BaseTrainer(ABC):
    def __init__(
        self,
        config: Dict[str, Any],
        dataset,
        log_dir: str = "results/logs",
        checkpoint_dir: str = "results/checkpoints",
    ):
        self.device = _DEVICE
        self.config = config
        self.dataset = dataset
        self.log_dir = log_dir
        self.checkpoint_dir = checkpoint_dir
        self.algorithm_name = config.get("algorithm_name", "unknown")

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.train_history: List[Dict] = []
        self.eval_history: List[Dict] = []
        self._build_model()

    @abstractmethod
    def _build_model(self):
        pass

    @abstractmethod
    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        pass

    @abstractmethod
    def predict_action(self, observation: np.ndarray, **kwargs) -> np.ndarray:
        pass

    def train(
        self,
        n_steps: int,
        batch_size: int,
        eval_every: int = 1000,
        save_every: int = 5000,
        eval_fn=None,
    ) -> List[Dict]:
        print(f"\n{'='*60}")
        print(f"Training: {self.algorithm_name}")
        print(f"Steps: {n_steps} | Batch: {batch_size}")
        print(f"{'='*60}")

        start_time = time.time()
        pbar = tqdm(range(1, n_steps + 1), desc=self.algorithm_name)

        for step in pbar:
            batch = self.dataset.sample_batch(batch_size)
            with tf.device(self.device):
                metrics = self.train_step(batch)
            metrics["step"] = step
            metrics["time"] = time.time() - start_time
            self.train_history.append(metrics)

            if step % 100 == 0:
                desc_parts = [f"{k}={v:.4f}" for k, v in metrics.items() if k not in ("step", "time")]
                pbar.set_postfix_str(" | ".join(desc_parts[:3]))

            if eval_fn is not None and step % eval_every == 0:
                eval_result = eval_fn(self, step)
                eval_result["step"] = step
                self.eval_history.append(eval_result)
                print(f"\n[Eval @ {step}] {eval_result}")

            if step % save_every == 0:
                self.save_checkpoint(step)

        self.save_history()
        return self.train_history

    def save_checkpoint(self, step: int):
        path = os.path.join(self.checkpoint_dir, f"{self.algorithm_name}_step{step}")
        os.makedirs(path, exist_ok=True)
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, tf.keras.Model):
                attr.save_weights(os.path.join(path, f"{attr_name}.weights.h5"))
        print(f"[Checkpoint] Saved at step {step} -> {path}")

    def load_checkpoint(self, path: str):
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, tf.keras.Model):
                weight_path = os.path.join(path, f"{attr_name}.weights.h5")
                if os.path.exists(weight_path):
                    attr.load_weights(weight_path)

    def save_history(self):
        path = os.path.join(self.log_dir, f"{self.algorithm_name}_train_history.json")
        with open(path, "w") as f:
            json.dump(self.train_history, f, indent=2)
        if self.eval_history:
            eval_path = os.path.join(self.log_dir, f"{self.algorithm_name}_eval_history.json")
            with open(eval_path, "w") as f:
                json.dump(self.eval_history, f, indent=2)

    def get_train_metrics_summary(self) -> Dict[str, float]:
        if not self.train_history:
            return {}
        last_n = self.train_history[-100:]
        summary = {}
        for key in last_n[0].keys():
            if key not in ("step", "time"):
                summary[f"final_{key}"] = float(np.mean([m[key] for m in last_n]))
        return summary
