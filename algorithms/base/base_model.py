import tensorflow as tf
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseModel(tf.keras.Model, ABC):
    def __init__(self, config: Dict[str, Any], name: str = "BaseModel"):
        super().__init__(name=name)
        self.config = config

    @abstractmethod
    def call(self, inputs, training: bool = False):
        pass

    def get_config(self) -> Dict[str, Any]:
        return self.config

    def save_weights_to(self, path: str):
        self.save_weights(path)

    def load_weights_from(self, path: str):
        self.load_weights(path)

    def count_parameters(self) -> int:
        return int(sum(tf.size(p).numpy() for p in self.trainable_variables))

    def summary_str(self) -> str:
        lines = [f"Model: {self.name}"]
        for layer in self.layers:
            lines.append(f"  {layer.name}: {layer.count_params()} params")
        lines.append(f"  Total trainable params: {self.count_parameters()}")
        return "\n".join(lines)
