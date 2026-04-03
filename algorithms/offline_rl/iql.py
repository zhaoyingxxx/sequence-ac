import numpy as np
import tensorflow as tf
from typing import Dict, Any
from algorithms.base import BaseTrainer


def build_mlp(input_dim, hidden_dims, output_dim, activation="relu", output_activation=None):
    layers = [tf.keras.layers.InputLayer(shape=(input_dim,))]
    for dim in hidden_dims:
        layers.append(tf.keras.layers.Dense(dim, activation=activation))
    layers.append(tf.keras.layers.Dense(output_dim, activation=output_activation))
    return tf.keras.Sequential(layers)


class IQLTrainer(BaseTrainer):
    def __init__(self, config: Dict[str, Any], dataset, **kwargs):
        super().__init__(config, dataset, **kwargs)

    def _build_model(self):
        cfg = self.config
        obs_dim = cfg["obs_dim"]
        act_dim = cfg["act_dim"]
        hidden_dims = cfg.get("hidden_dims", [256, 256])
        lr = cfg.get("lr", 3e-4)

        self.policy = build_mlp(obs_dim, hidden_dims, act_dim * 2)
        self.qf1 = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.qf2 = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.vf = build_mlp(obs_dim, hidden_dims, 1)
        self.qf1_target = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.qf2_target = build_mlp(obs_dim + act_dim, hidden_dims, 1)

        self.qf1_target.set_weights(self.qf1.get_weights())
        self.qf2_target.set_weights(self.qf2.get_weights())

        self.policy_opt = tf.keras.optimizers.Adam(lr)
        self.qf_opt = tf.keras.optimizers.Adam(lr)
        self.vf_opt = tf.keras.optimizers.Adam(lr)

        self.gamma = cfg.get("gamma", 0.99)
        self.tau = cfg.get("tau", 0.005)
        self.iql_tau = cfg.get("iql_tau", 0.7)
        self.beta = cfg.get("beta", 3.0)
        self.obs_dim = obs_dim
        self.act_dim = act_dim

    def _soft_update(self):
        for src, tgt in [(self.qf1, self.qf1_target), (self.qf2, self.qf2_target)]:
            new_weights = [self.tau * s + (1 - self.tau) * t
                           for s, t in zip(src.get_weights(), tgt.get_weights())]
            tgt.set_weights(new_weights)

    def _expectile_loss(self, diff, tau):
        weight = tf.where(diff > 0, tau, 1 - tau)
        return tf.reduce_mean(weight * tf.square(diff))

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        obs = batch["observations"]
        acts = batch["actions"]
        rews = batch["rewards"]
        next_obs = batch["next_observations"]
        dones = batch["terminals"]

        with tf.GradientTape() as vf_tape:
            q1_target = tf.squeeze(self.qf1_target(tf.concat([obs, acts], -1)), -1)
            q2_target = tf.squeeze(self.qf2_target(tf.concat([obs, acts], -1)), -1)
            q_target = tf.minimum(q1_target, q2_target)
            v_pred = tf.squeeze(self.vf(obs), -1)
            vf_loss = self._expectile_loss(tf.stop_gradient(q_target) - v_pred, self.iql_tau)

        grads = vf_tape.gradient(vf_loss, self.vf.trainable_variables)
        self.vf_opt.apply_gradients(zip(grads, self.vf.trainable_variables))

        with tf.GradientTape() as qf_tape:
            v_next = tf.squeeze(self.vf(next_obs), -1)
            q_backup = rews + self.gamma * (1 - dones) * tf.stop_gradient(v_next)
            q1_pred = tf.squeeze(self.qf1(tf.concat([obs, acts], -1)), -1)
            q2_pred = tf.squeeze(self.qf2(tf.concat([obs, acts], -1)), -1)
            qf_loss = tf.reduce_mean(tf.square(q1_pred - q_backup)) + tf.reduce_mean(tf.square(q2_pred - q_backup))

        qf_vars = self.qf1.trainable_variables + self.qf2.trainable_variables
        grads = qf_tape.gradient(qf_loss, qf_vars)
        self.qf_opt.apply_gradients(zip(grads, qf_vars))

        with tf.GradientTape() as policy_tape:
            out = self.policy(obs, training=True)
            mean, log_std = tf.split(out, 2, axis=-1)
            log_std = tf.clip_by_value(log_std, -20, 2)
            std = tf.exp(log_std)
            noise = tf.random.normal(tf.shape(mean))
            pi = tf.tanh(mean + std * noise)
            log_prob = tf.reduce_sum(
                -0.5 * (noise ** 2 + tf.math.log(2 * np.pi)) - log_std
                - tf.math.log(1 - pi ** 2 + 1e-6), axis=-1
            )

            v_pred_sg = tf.stop_gradient(tf.squeeze(self.vf(obs), -1))
            q1_pi = tf.stop_gradient(tf.squeeze(self.qf1(tf.concat([obs, pi], -1)), -1))
            q2_pi = tf.stop_gradient(tf.squeeze(self.qf2(tf.concat([obs, pi], -1)), -1))
            q_pi = tf.minimum(q1_pi, q2_pi)
            advantage = q_pi - v_pred_sg
            exp_adv = tf.exp(self.beta * advantage)
            exp_adv = tf.clip_by_value(exp_adv, 0, 100.0)
            policy_loss = -tf.reduce_mean(exp_adv * log_prob)

        grads = policy_tape.gradient(policy_loss, self.policy.trainable_variables)
        self.policy_opt.apply_gradients(zip(grads, self.policy.trainable_variables))

        self._soft_update()

        return {
            "vf_loss": float(vf_loss),
            "qf_loss": float(qf_loss),
            "policy_loss": float(policy_loss),
        }

    def predict_action(self, observation: np.ndarray, **kwargs) -> np.ndarray:
        obs = tf.constant(observation[None], dtype=tf.float32)
        out = self.policy(obs, training=False)
        mean, _ = tf.split(out, 2, axis=-1)
        return tf.tanh(mean).numpy()[0]
