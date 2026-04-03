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


class TD3BCTrainer(BaseTrainer):
    def __init__(self, config: Dict[str, Any], dataset, **kwargs):
        super().__init__(config, dataset, **kwargs)

    def _build_model(self):
        cfg = self.config
        obs_dim = cfg["obs_dim"]
        act_dim = cfg["act_dim"]
        hidden_dims = cfg.get("hidden_dims", [256, 256])
        lr = cfg.get("lr", 3e-4)

        self.actor = build_mlp(obs_dim, hidden_dims, act_dim, output_activation="tanh")
        self.actor_target = build_mlp(obs_dim, hidden_dims, act_dim, output_activation="tanh")
        self.critic1 = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.critic2 = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.critic1_target = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.critic2_target = build_mlp(obs_dim + act_dim, hidden_dims, 1)

        self.actor_target.set_weights(self.actor.get_weights())
        self.critic1_target.set_weights(self.critic1.get_weights())
        self.critic2_target.set_weights(self.critic2.get_weights())

        self.actor_opt = tf.keras.optimizers.Adam(lr)
        self.critic_opt = tf.keras.optimizers.Adam(lr)

        self.gamma = cfg.get("gamma", 0.99)
        self.tau = cfg.get("tau", 0.005)
        self.alpha = cfg.get("alpha", 2.5)
        self.policy_noise = cfg.get("policy_noise", 0.2)
        self.noise_clip = cfg.get("noise_clip", 0.5)
        self.policy_freq = cfg.get("policy_freq", 2)
        self.act_dim = act_dim
        self.obs_dim = obs_dim
        self._step = 0

    def _soft_update(self):
        pairs = [
            (self.actor, self.actor_target),
            (self.critic1, self.critic1_target),
            (self.critic2, self.critic2_target),
        ]
        for src, tgt in pairs:
            new_weights = [self.tau * s + (1 - self.tau) * t
                           for s, t in zip(src.get_weights(), tgt.get_weights())]
            tgt.set_weights(new_weights)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        obs = batch["observations"]
        acts = batch["actions"]
        rews = batch["rewards"]
        next_obs = batch["next_observations"]
        dones = batch["terminals"]
        self._step += 1

        with tf.GradientTape() as critic_tape:
            noise = tf.random.normal(tf.shape(acts)) * self.policy_noise
            noise = tf.clip_by_value(noise, -self.noise_clip, self.noise_clip)
            next_acts = tf.clip_by_value(self.actor_target(next_obs) + noise, -1, 1)

            q1_next = tf.squeeze(self.critic1_target(tf.concat([next_obs, next_acts], -1)), -1)
            q2_next = tf.squeeze(self.critic2_target(tf.concat([next_obs, next_acts], -1)), -1)
            q_next = tf.minimum(q1_next, q2_next)
            target_q = tf.stop_gradient(rews + self.gamma * (1 - dones) * q_next)

            q1_pred = tf.squeeze(self.critic1(tf.concat([obs, acts], -1)), -1)
            q2_pred = tf.squeeze(self.critic2(tf.concat([obs, acts], -1)), -1)
            critic_loss = tf.reduce_mean(tf.square(q1_pred - target_q)) + tf.reduce_mean(tf.square(q2_pred - target_q))

        critic_vars = self.critic1.trainable_variables + self.critic2.trainable_variables
        grads = critic_tape.gradient(critic_loss, critic_vars)
        self.critic_opt.apply_gradients(zip(grads, critic_vars))

        actor_loss = 0.0
        if self._step % self.policy_freq == 0:
            with tf.GradientTape() as actor_tape:
                pi = self.actor(obs, training=True)
                q_pi = tf.squeeze(self.critic1(tf.concat([obs, pi], -1)), -1)
                lam = self.alpha / (tf.reduce_mean(tf.abs(q_pi)) + 1e-8)
                bc_loss = tf.reduce_mean(tf.square(pi - acts))
                actor_loss_val = -lam * tf.reduce_mean(q_pi) + bc_loss

            grads = actor_tape.gradient(actor_loss_val, self.actor.trainable_variables)
            self.actor_opt.apply_gradients(zip(grads, self.actor.trainable_variables))
            actor_loss = float(actor_loss_val)
            self._soft_update()

        return {
            "critic_loss": float(critic_loss),
            "actor_loss": actor_loss,
        }

    def predict_action(self, observation: np.ndarray, **kwargs) -> np.ndarray:
        obs = tf.constant(observation[None], dtype=tf.float32)
        return self.actor(obs, training=False).numpy()[0]
