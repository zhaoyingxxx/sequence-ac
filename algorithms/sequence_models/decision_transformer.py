import numpy as np
import tensorflow as tf
from typing import Dict, Any, Optional
from algorithms.base import BaseTrainer


class MultiHeadSelfAttention(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1, causal: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.scale = self.head_dim ** -0.5

        self.qkv_proj = tf.keras.layers.Dense(3 * embed_dim, use_bias=False)
        self.out_proj = tf.keras.layers.Dense(embed_dim)
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, x, training: bool = False):
        B, T, C = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        qkv = self.qkv_proj(x)
        qkv = tf.reshape(qkv, (B, T, 3, self.num_heads, self.head_dim))
        qkv = tf.transpose(qkv, perm=[2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = tf.matmul(q, k, transpose_b=True) * self.scale

        if self.causal:
            mask = tf.linalg.band_part(tf.ones((T, T)), -1, 0)
            mask = tf.cast(mask == 0, tf.float32) * -1e9
            attn = attn + mask

        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.dropout(attn, training=training)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, perm=[0, 2, 1, 3])
        out = tf.reshape(out, (B, T, C))
        return self.out_proj(out)


class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ffn_dim, activation="gelu"),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embed_dim),
            tf.keras.layers.Dropout(dropout),
        ])

    def call(self, x, training: bool = False):
        x = x + self.attn(self.ln1(x), training=training)
        x = x + self.ffn(self.ln2(x), training=training)
        return x


class DecisionTransformer(tf.keras.Model):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        seq_len: int = 20,
        dropout: float = 0.1,
        max_timestep: int = 1000,
    ):
        super().__init__(name="DecisionTransformer")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.embed_dim = embed_dim
        self.seq_len = seq_len

        self.obs_embed = tf.keras.layers.Dense(embed_dim)
        self.act_embed = tf.keras.layers.Dense(embed_dim)
        self.rtg_embed = tf.keras.layers.Dense(embed_dim)
        self.timestep_embed = tf.keras.layers.Embedding(max_timestep + 1, embed_dim)

        self.pos_embed = tf.keras.layers.Embedding(3 * seq_len, embed_dim)
        self.embed_ln = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.embed_dropout = tf.keras.layers.Dropout(dropout)

        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, 4 * embed_dim, dropout)
            for _ in range(num_layers)
        ]

        self.ln_out = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.action_head = tf.keras.layers.Dense(act_dim, activation="tanh")

    def call(self, observations, actions, returns_to_go, timesteps, training: bool = False):
        B = tf.shape(observations)[0]
        T = tf.shape(observations)[1]

        ts_emb = self.timestep_embed(timesteps)
        obs_emb = self.obs_embed(observations) + ts_emb
        act_emb = self.act_embed(actions) + ts_emb
        rtg_emb = self.rtg_embed(tf.expand_dims(returns_to_go, -1)) + ts_emb

        stacked = tf.stack([rtg_emb, obs_emb, act_emb], axis=2)
        stacked = tf.reshape(stacked, (B, 3 * T, self.embed_dim))

        positions = tf.range(3 * T)
        pos_emb = self.pos_embed(positions)
        x = self.embed_dropout(self.embed_ln(stacked + pos_emb), training=training)

        for block in self.transformer_blocks:
            x = block(x, training=training)

        x = self.ln_out(x)
        obs_tokens = x[:, 1::3, :]
        action_preds = self.action_head(obs_tokens)
        return action_preds


class DecisionTransformerTrainer(BaseTrainer):
    def __init__(self, config: Dict[str, Any], dataset, **kwargs):
        super().__init__(config, dataset, **kwargs)

    def _build_model(self):
        cfg = self.config
        self.model = DecisionTransformer(
            obs_dim=cfg["obs_dim"],
            act_dim=cfg["act_dim"],
            embed_dim=cfg.get("embed_dim", 128),
            num_heads=cfg.get("num_heads", 4),
            num_layers=cfg.get("num_layers", 3),
            seq_len=cfg.get("seq_len", 20),
            dropout=cfg.get("dropout", 0.1),
            max_timestep=cfg.get("max_timestep", 1000),
        )
        lr = cfg.get("lr", 1e-4)
        self._warmup_steps = cfg.get("warmup_steps", 500)
        self._base_lr = lr
        self.optimizer = tf.keras.optimizers.Adam(lr, clipnorm=0.25)
        self._step_count = 0

    def _update_lr(self):
        if self._step_count < self._warmup_steps:
            lr = self._base_lr * (self._step_count + 1) / self._warmup_steps
        else:
            lr = self._base_lr
        self.optimizer.learning_rate.assign(lr)

    def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
        self._update_lr()
        obs = tf.constant(batch["observations"], dtype=tf.float32)
        acts = tf.constant(batch["actions"], dtype=tf.float32)
        rtgs = tf.constant(batch["returns_to_go"], dtype=tf.float32)
        ts = tf.constant(batch["timesteps"], dtype=tf.int32)
        mask = tf.constant(batch["mask"], dtype=tf.float32)

        with tf.GradientTape() as tape:
            pred_acts = self.model(obs, acts, rtgs, ts, training=True)
            loss_per = tf.reduce_mean(tf.square(pred_acts - acts), axis=-1)
            loss = tf.reduce_sum(loss_per * mask) / (tf.reduce_sum(mask) + 1e-8)

        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        self._step_count += 1
        return {"dt_loss": float(loss), "lr": float(self.optimizer.learning_rate)}

    def predict_action(
        self,
        observation: np.ndarray,
        context_obs: Optional[np.ndarray] = None,
        context_acts: Optional[np.ndarray] = None,
        context_rtgs: Optional[np.ndarray] = None,
        context_ts: Optional[np.ndarray] = None,
        target_return: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        seq_len = self.config.get("seq_len", 20)

        if context_obs is None:
            obs_seq = np.zeros((1, seq_len, self.config["obs_dim"]), dtype=np.float32)
            act_seq = np.zeros((1, seq_len, self.config["act_dim"]), dtype=np.float32)
            rtg_seq = np.zeros((1, seq_len), dtype=np.float32)
            ts_seq = np.zeros((1, seq_len), dtype=np.int32)
            obs_seq[0, -1] = observation
            rtg_seq[0, -1] = target_return
        else:
            n_ctx = len(context_obs)
            T = min(n_ctx + 1, seq_len)
            obs_seq = np.zeros((1, seq_len, self.config["obs_dim"]), dtype=np.float32)
            act_seq = np.zeros((1, seq_len, self.config["act_dim"]), dtype=np.float32)
            rtg_seq = np.zeros((1, seq_len), dtype=np.float32)
            ts_seq = np.zeros((1, seq_len), dtype=np.int32)

            n_hist = T - 1
            if n_hist > 0:
                obs_seq[0, -T:-1] = context_obs[-n_hist:]
            obs_seq[0, -1] = observation

            if context_acts is not None and len(context_acts) > 0 and n_hist > 0:
                act_seq[0, -T:-1] = context_acts[-n_hist:]

            if context_rtgs is not None and len(context_rtgs) >= T:
                rtg_seq[0, -T:] = context_rtgs[-T:]
            else:
                rtg_seq[0, -1] = target_return

            if context_ts is not None and len(context_ts) >= n_hist and n_hist > 0:
                ts_seq[0, -T:-1] = context_ts[-n_hist:]
                ts_seq[0, -1] = context_ts[-1] + 1
            else:
                ts_seq[0, -T:] = np.arange(T)

        obs_t = tf.constant(obs_seq, dtype=tf.float32)
        act_t = tf.constant(act_seq, dtype=tf.float32)
        rtg_t = tf.constant(rtg_seq, dtype=tf.float32)
        ts_t = tf.constant(ts_seq, dtype=tf.int32)

        pred = self.model(obs_t, act_t, rtg_t, ts_t, training=False)
        return pred.numpy()[0, -1]
