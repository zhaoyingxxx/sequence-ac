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


class CQLTrainer(BaseTrainer):
    def __init__(self, config: Dict[str, Any], dataset, **kwargs):
        super().__init__(config, dataset, **kwargs)

    def _build_model(self):
        cfg = self.config
        obs_dim = cfg["obs_dim"]
        act_dim = cfg["act_dim"]
        hidden_dims = cfg.get("hidden_dims", [256, 256])
        lr = cfg.get("lr", 3e-4)

        self.policy = build_mlp(obs_dim, hidden_dims, act_dim * 2, output_activation=None)
        self.q1 = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.q2 = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.q1_target = build_mlp(obs_dim + act_dim, hidden_dims, 1)
        self.q2_target = build_mlp(obs_dim + act_dim, hidden_dims, 1)

        self.q1_target.set_weights(self.q1.get_weights())
        self.q2_target.set_weights(self.q2.get_weights())

        self.actor_opt = tf.keras.optimizers.Adam(lr)
        self.critic_opt = tf.keras.optimizers.Adam(lr)

        self.log_alpha = tf.Variable(0.0, trainable=True, dtype=tf.float32)
        self.alpha_opt = tf.keras.optimizers.Adam(lr)
        self.target_entropy = -act_dim
        self.alpha = tf.exp(self.log_alpha)

        self.gamma = cfg.get("gamma", 0.99)
        self.tau = cfg.get("tau", 0.005)
        self.cql_alpha = cfg.get("cql_alpha", 1.0)
        self.cql_n_actions = cfg.get("cql_n_actions", 10)
        self.act_dim = act_dim
        self.obs_dim = obs_dim

    def _sample_action(self, obs):
        out = self.policy(obs, training=True)
        mean, log_std = tf.split(out, 2, axis=-1)
        log_std = tf.clip_by_value(log_std, -20, 2)
        std = tf.exp(log_std)
        noise = tf.random.normal(tf.shape(mean))
        raw = mean + std * noise
        action = tf.tanh(raw)
        log_prob = tf.reduce_sum(
            -0.5 * (noise ** 2 + tf.math.log(2 * np.pi)) - log_std
            - tf.math.log(1 - action ** 2 + 1e-6),
            axis=-1
        )
        return action, log_prob

    def _soft_update(self):
        for src, tgt in [(self.q1, self.q1_target), (self.q2, self.q2_target)]:
            new_weights = [self.tau * s + (1 - self.tau) * t
                           for s, t in zip(src.get_weights(), tgt.get_weights())]
            tgt.set_weights(new_weights)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        obs = batch["observations"]
        acts = batch["actions"]
        rews = batch["rewards"]
        next_obs = batch["next_observations"]
        dones = batch["terminals"]

        self.alpha = tf.exp(self.log_alpha)

        with tf.GradientTape() as critic_tape:
            next_acts, next_log_probs = self._sample_action(next_obs)
            q1_next = tf.squeeze(self.q1_target(tf.concat([next_obs, next_acts], -1)), -1)
            q2_next = tf.squeeze(self.q2_target(tf.concat([next_obs, next_acts], -1)), -1)
            q_next = tf.minimum(q1_next, q2_next) - self.alpha * next_log_probs
            target_q = rews + self.gamma * (1 - dones) * q_next
            target_q = tf.stop_gradient(target_q)

            q1_pred = tf.squeeze(self.q1(tf.concat([obs, acts], -1)), -1)
            q2_pred = tf.squeeze(self.q2(tf.concat([obs, acts], -1)), -1)
            bellman_loss = tf.reduce_mean(tf.square(q1_pred - target_q)) + tf.reduce_mean(tf.square(q2_pred - target_q))

            B = tf.shape(obs)[0]
            obs_rep = tf.repeat(tf.expand_dims(obs, 1), self.cql_n_actions, axis=1)
            obs_rep_flat = tf.reshape(obs_rep, (-1, self.obs_dim))

            rand_acts = tf.random.uniform((B * self.cql_n_actions, self.act_dim), -1, 1)
            pi_acts, pi_lps = self._sample_action(obs_rep_flat)

            q1_rand = tf.reshape(tf.squeeze(self.q1(tf.concat([obs_rep_flat, rand_acts], -1)), -1), (B, self.cql_n_actions))
            q2_rand = tf.reshape(tf.squeeze(self.q2(tf.concat([obs_rep_flat, rand_acts], -1)), -1), (B, self.cql_n_actions))
            q1_pi = tf.reshape(tf.squeeze(self.q1(tf.concat([obs_rep_flat, pi_acts], -1)), -1), (B, self.cql_n_actions))
            q2_pi = tf.reshape(tf.squeeze(self.q2(tf.concat([obs_rep_flat, pi_acts], -1)), -1), (B, self.cql_n_actions))

            q1_cat = tf.concat([q1_rand, q1_pi], axis=1)
            q2_cat = tf.concat([q2_rand, q2_pi], axis=1)
            q1_logsumexp = tf.reduce_logsumexp(q1_cat, axis=1)
            q2_logsumexp = tf.reduce_logsumexp(q2_cat, axis=1)

            cql_loss = tf.reduce_mean(q1_logsumexp - q1_pred) + tf.reduce_mean(q2_logsumexp - q2_pred)
            critic_loss = bellman_loss + self.cql_alpha * cql_loss

        critic_vars = self.q1.trainable_variables + self.q2.trainable_variables
        grads = critic_tape.gradient(critic_loss, critic_vars)
        self.critic_opt.apply_gradients(zip(grads, critic_vars))

        with tf.GradientTape() as actor_tape:
            pi_acts, log_probs = self._sample_action(obs)
            q1_pi = tf.squeeze(self.q1(tf.concat([obs, pi_acts], -1)), -1)
            q2_pi = tf.squeeze(self.q2(tf.concat([obs, pi_acts], -1)), -1)
            q_pi = tf.minimum(q1_pi, q2_pi)
            actor_loss = tf.reduce_mean(self.alpha * log_probs - q_pi)

        grads = actor_tape.gradient(actor_loss, self.policy.trainable_variables)
        self.actor_opt.apply_gradients(zip(grads, self.policy.trainable_variables))

        with tf.GradientTape() as alpha_tape:
            pi_acts, log_probs = self._sample_action(obs)
            alpha_loss = -tf.reduce_mean(self.log_alpha * tf.stop_gradient(log_probs + self.target_entropy))

        grads = alpha_tape.gradient(alpha_loss, [self.log_alpha])
        self.alpha_opt.apply_gradients(zip(grads, [self.log_alpha]))

        self._soft_update()

        return {
            "critic_loss": float(bellman_loss),
            "cql_loss": float(cql_loss),
            "actor_loss": float(actor_loss),
            "alpha": float(self.alpha),
        }

    def predict_action(self, observation: np.ndarray, **kwargs) -> np.ndarray:
        obs = tf.constant(observation[None], dtype=tf.float32)
        out = self.policy(obs, training=False)
        mean, _ = tf.split(out, 2, axis=-1)
        return tf.tanh(mean).numpy()[0]
