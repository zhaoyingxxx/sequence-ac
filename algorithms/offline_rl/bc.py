import numpy as np
import tensorflow as tf
from typing import Dict, Any
from algorithms.base import BaseTrainer


def build_mlp(hidden_dims, output_dim, activation="relu", output_activation=None):
    layers = []
    for dim in hidden_dims:
        layers.append(tf.keras.layers.Dense(dim, activation=activation))
    layers.append(tf.keras.layers.Dense(output_dim, activation=output_activation))
    return tf.keras.Sequential(layers)


class BCTrainer(BaseTrainer):
    def __init__(self, config: Dict[str, Any], dataset, **kwargs):
        super().__init__(config, dataset, **kwargs)

    def _build_model(self):
        obs_dim = self.config["obs_dim"]
        act_dim = self.config["act_dim"]
        hidden_dims = self.config.get("hidden_dims", [256, 256])
        lr = self.config.get("lr", 3e-4)

        self.policy = build_mlp(hidden_dims, act_dim, activation="relu", output_activation="tanh")
        self.policy.build((None, obs_dim))
        self.optimizer = tf.keras.optimizers.Adam(lr)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        obs = batch["observations"]
        actions = batch["actions"]

        with tf.GradientTape() as tape:
            pred_actions = self.policy(obs, training=True)
            loss = tf.reduce_mean(tf.square(pred_actions - actions))

        grads = tape.gradient(loss, self.policy.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.policy.trainable_variables))
        return {"bc_loss": float(loss)}

    def predict_action(self, observation: np.ndarray, **kwargs) -> np.ndarray:
        obs = tf.constant(observation[None], dtype=tf.float32)
        action = self.policy(obs, training=False)
        return action.numpy()[0]
