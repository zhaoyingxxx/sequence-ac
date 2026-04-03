import os
import json
import time
from collections import defaultdict
from typing import Dict, Any, List, Optional


class MetricLogger:
    def __init__(self, log_dir: str, experiment_name: str):
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.metrics: Dict[str, List] = defaultdict(list)
        self._start_time = time.time()
        os.makedirs(log_dir, exist_ok=True)

    def log(self, step: int, **kwargs):
        for k, v in kwargs.items():
            self.metrics[k].append({"step": step, "value": float(v), "time": time.time() - self._start_time})

    def save(self):
        path = os.path.join(self.log_dir, f"{self.experiment_name}_metrics.json")
        with open(path, "w") as f:
            json.dump(dict(self.metrics), f, indent=2)

    def get_recent(self, key: str, n: int = 10) -> List[float]:
        if key not in self.metrics:
            return []
        return [m["value"] for m in self.metrics[key][-n:]]
