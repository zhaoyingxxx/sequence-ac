import numpy as np
import tensorflow as tf
from typing import Dict, Any, List, Optional
from algorithms.base import BaseTrainer


class DiscreteEmbedding(tf.keras.layers.Layer):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.embedding = tf.keras.layers.Embedding(vocab_size, embed_dim)

    def call(self, x):
        return self.embedding(x)


class TTTransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout,
        )
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ffn_dim, activation="gelu"),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embed_dim),
            tf.keras.layers.Dropout(dropout),
        ])
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x, training: bool = False):
        T = tf.shape(x)[1]
        causal_mask = tf.linalg.band_part(tf.ones((T, T)), -1, 0)
        causal_mask = tf.cast(causal_mask, tf.bool)

        normed = self.ln1(x)
        attn_out = self.attn(
            normed, normed, normed,
            attention_mask=causal_mask,
            training=training,
        )
        x = x + self.dropout(attn_out, training=training)
        x = x + self.ffn(self.ln2(x), training=training)
        return x


class TrajectoryTransformer(tf.keras.Model):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        seq_len: int = 20,
        vocab_size: int = 100,
        dropout: float = 0.1,
        max_timestep: int = 1000,
    ):
        super().__init__(name="TrajectoryTransformer")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.vocab_size = vocab_size

        self.obs_embed = tf.keras.layers.Dense(embed_dim)
        self.act_embed = tf.keras.layers.Dense(embed_dim)
        self.rew_embed = tf.keras.layers.Dense(embed_dim)
        self.val_embed = tf.keras.layers.Dense(embed_dim)
        self.timestep_embed = tf.keras.layers.Embedding(max_timestep + 1, embed_dim)

        tokens_per_step = obs_dim + act_dim + 1 + 1
        self.pos_embed = tf.keras.layers.Embedding(seq_len * tokens_per_step + 2, embed_dim)
        self.embed_ln = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.embed_dropout = tf.keras.layers.Dropout(dropout)

        self.blocks = [
            TTTransformerBlock(embed_dim, num_heads, 4 * embed_dim, dropout)
            for _ in range(num_layers)
        ]

        self.ln_out = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.obs_head = tf.keras.layers.Dense(obs_dim)
        self.act_head = tf.keras.layers.Dense(act_dim, activation="tanh")
        self.rew_head = tf.keras.layers.Dense(1)
        self.value_head = tf.keras.layers.Dense(1)

    def call(self, observations, actions, rewards, timesteps, training: bool = False):
        B = tf.shape(observations)[0]
        T = tf.shape(observations)[1]

        ts_emb = self.timestep_embed(timesteps)

        obs_tokens = self.obs_embed(observations) + ts_emb
        act_tokens = self.act_embed(actions) + ts_emb
        rew_tokens = self.rew_embed(tf.expand_dims(rewards, -1)) + ts_emb
        val_tokens = self.val_embed(tf.zeros((B, T, 1))) + ts_emb

        stacked = tf.stack([obs_tokens, act_tokens, rew_tokens, val_tokens], axis=2)
        stacked = tf.reshape(stacked, (B, 4 * T, self.embed_dim))

        positions = tf.range(4 * T)
        pos_emb = self.pos_embed(positions)
        x = self.embed_dropout(self.embed_ln(stacked + pos_emb), training=training)

        for block in self.blocks:
            x = block(x, training=training)

        x = self.ln_out(x)

        obs_preds = self.obs_head(x[:, 0::4, :])
        act_preds = self.act_head(x[:, 1::4, :])
        rew_preds = self.rew_head(x[:, 2::4, :])
        val_preds = self.value_head(x[:, 3::4, :])

        return obs_preds, act_preds, tf.squeeze(rew_preds, -1), tf.squeeze(val_preds, -1)


class TrajectoryTransformerTrainer(BaseTrainer):
    def __init__(self, config: Dict[str, Any], dataset, **kwargs):
        super().__init__(config, dataset, **kwargs)

    def _build_model(self):
        cfg = self.config
        self.model = TrajectoryTransformer(
            obs_dim=cfg["obs_dim"],
            act_dim=cfg["act_dim"],
            embed_dim=cfg.get("embed_dim", 128),
            num_heads=cfg.get("num_heads", 4),
            num_layers=cfg.get("num_layers", 4),
            seq_len=cfg.get("seq_len", 20),
            dropout=cfg.get("dropout", 0.1),
            max_timestep=cfg.get("max_timestep", 1000),
        )
        self._base_lr = cfg.get("lr", 1e-4)
        self._warmup_steps = cfg.get("warmup_steps", 500)
        self._step_count = 0
        self.optimizer = tf.keras.optimizers.Adam(self._base_lr, clipnorm=0.25)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self._step_count += 1
        if self._step_count <= self._warmup_steps:
            lr = self._base_lr * self._step_count / self._warmup_steps
            self.optimizer.learning_rate.assign(lr)

        obs = tf.constant(batch["observations"], dtype=tf.float32)
        acts = tf.constant(batch["actions"], dtype=tf.float32)
        rews = tf.constant(batch["rewards"], dtype=tf.float32)
        ts = tf.constant(batch["timesteps"], dtype=tf.int32)
        mask = tf.constant(batch["mask"], dtype=tf.float32)

        T = tf.shape(obs)[1]
        next_obs = tf.concat([obs[:, 1:, :], obs[:, -1:, :]], axis=1)

        with tf.GradientTape() as tape:
            obs_preds, act_preds, rew_preds, val_preds = self.model(obs, acts, rews, ts, training=True)

            obs_loss = tf.reduce_mean(tf.reduce_mean(tf.square(obs_preds - next_obs), axis=-1) * mask)
            act_loss = tf.reduce_mean(tf.reduce_mean(tf.square(act_preds - acts), axis=-1) * mask)
            rew_loss = tf.reduce_mean(tf.square(rew_preds - rews) * mask)

            loss = obs_loss + act_loss + rew_loss

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

        return {
            "tt_loss": float(loss),
            "obs_loss": float(obs_loss),
            "act_loss": float(act_loss),
            "rew_loss": float(rew_loss),
        }

    def predict_action(
        self,
        observation: np.ndarray,
        context_obs: Optional[np.ndarray] = None,
        context_acts: Optional[np.ndarray] = None,
        context_rews: Optional[np.ndarray] = None,
        context_ts: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        seq_len = self.config.get("seq_len", 20)
        obs_dim = self.config["obs_dim"]
        act_dim = self.config["act_dim"]

        obs_seq = np.zeros((1, seq_len, obs_dim), dtype=np.float32)
        act_seq = np.zeros((1, seq_len, act_dim), dtype=np.float32)
        rew_seq = np.zeros((1, seq_len), dtype=np.float32)
        ts_seq = np.zeros((1, seq_len), dtype=np.int32)

        if context_obs is not None:
            T = min(len(context_obs), seq_len - 1)
            obs_seq[0, -T-1:-1] = context_obs[-T:]
            if context_acts is not None:
                act_seq[0, -T-1:-1] = context_acts[-T:]
            if context_rews is not None:
                rew_seq[0, -T-1:-1] = context_rews[-T:]
            if context_ts is not None:
                ts_seq[0, -T-1:-1] = context_ts[-T:]

        obs_seq[0, -1] = observation
        if context_ts is not None and len(context_ts) > 0:
            ts_seq[0, -1] = context_ts[-1] + 1

        obs_t = tf.constant(obs_seq)
        act_t = tf.constant(act_seq)
        rew_t = tf.constant(rew_seq)
        ts_t = tf.constant(ts_seq)

        _, act_preds, _, _ = self.model(obs_t, act_t, rew_t, ts_t, training=False)
        return act_preds.numpy()[0, -1]
