import os
import numpy as np
import h5py
from typing import Dict, Optional, Tuple, List
import tensorflow as tf


ENV_SPECS = {
    "hopper": {"obs_dim": 11, "act_dim": 3, "max_episode_steps": 1000, "ref_min_score": -20.272305, "ref_max_score": 3234.3},
    "halfcheetah": {"obs_dim": 17, "act_dim": 6, "max_episode_steps": 1000, "ref_min_score": -280.178953, "ref_max_score": 12135.0},
    "walker2d": {"obs_dim": 17, "act_dim": 6, "max_episode_steps": 1000, "ref_min_score": 1.629008, "ref_max_score": 4592.3},
    "ant": {"obs_dim": 27, "act_dim": 8, "max_episode_steps": 1000, "ref_min_score": -325.6, "ref_max_score": 3879.7},
}


def get_env_spec(dataset_name: str) -> Dict:
    for env_name, spec in ENV_SPECS.items():
        if env_name in dataset_name:
            return spec
    raise ValueError(f"Unknown environment in dataset: {dataset_name}")


def load_d4rl_dataset(hdf5_path: str) -> Dict[str, np.ndarray]:
    with h5py.File(hdf5_path, "r") as f:
        data = {
            "observations": f["observations"][:].astype(np.float32),
            "actions": f["actions"][:].astype(np.float32),
            "rewards": f["rewards"][:].astype(np.float32),
            "terminals": f["terminals"][:].astype(np.bool_),
            "timeouts": f["timeouts"][:].astype(np.bool_) if "timeouts" in f else np.zeros(len(f["rewards"]), dtype=np.bool_),
        }
        if "next_observations" in f:
            data["next_observations"] = f["next_observations"][:].astype(np.float32)
        else:
            data["next_observations"] = np.concatenate([data["observations"][1:], data["observations"][-1:]], axis=0)
    return data


def get_dataset_stats(data: Dict[str, np.ndarray]) -> Dict:
    return {
        "n_transitions": len(data["observations"]),
        "obs_dim": data["observations"].shape[-1],
        "act_dim": data["actions"].shape[-1],
        "reward_mean": float(np.mean(data["rewards"])),
        "reward_std": float(np.std(data["rewards"])),
        "reward_min": float(np.min(data["rewards"])),
        "reward_max": float(np.max(data["rewards"])),
        "n_episodes": int(np.sum(data["terminals"]) + np.sum(data["timeouts"])),
    }


def split_into_trajectories(data: Dict[str, np.ndarray]) -> List[Dict[str, np.ndarray]]:
    done_flags = data["terminals"] | data["timeouts"]
    trajectories = []
    start = 0
    for i, done in enumerate(done_flags):
        if done:
            traj = {k: v[start : i + 1] for k, v in data.items()}
            trajectories.append(traj)
            start = i + 1
    if start < len(data["observations"]):
        traj = {k: v[start:] for k, v in data.items()}
        trajectories.append(traj)
    return trajectories


def compute_returns_to_go(rewards: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    rtg = np.zeros_like(rewards)
    cumulative = 0.0
    for i in reversed(range(len(rewards))):
        cumulative = rewards[i] + gamma * cumulative
        rtg[i] = cumulative
    return rtg


class D4RLDataset:
    def __init__(
        self,
        hdf5_path: str,
        dataset_name: str,
        normalize_obs: bool = True,
        normalize_reward: bool = False,
        reward_scale: float = 1.0,
        reward_shift: float = 0.0,
    ):
        self.dataset_name = dataset_name
        self.normalize_obs = normalize_obs
        self.normalize_reward = normalize_reward
        self.reward_scale = reward_scale
        self.reward_shift = reward_shift

        raw = load_d4rl_dataset(hdf5_path)
        self.data = raw
        self.stats = get_dataset_stats(raw)

        self.obs_mean = np.mean(raw["observations"], axis=0) if normalize_obs else 0.0
        self.obs_std = np.std(raw["observations"], axis=0) + 1e-8 if normalize_obs else 1.0

        if normalize_obs:
            self.data["observations"] = (raw["observations"] - self.obs_mean) / self.obs_std
            self.data["next_observations"] = (raw["next_observations"] - self.obs_mean) / self.obs_std

        self.data["rewards"] = raw["rewards"] * reward_scale + reward_shift

    def sample_batch(self, batch_size: int) -> Dict[str, tf.Tensor]:
        idxs = np.random.randint(0, self.stats["n_transitions"], size=batch_size)
        return {
            "observations": tf.constant(self.data["observations"][idxs]),
            "actions": tf.constant(self.data["actions"][idxs]),
            "rewards": tf.constant(self.data["rewards"][idxs]),
            "next_observations": tf.constant(self.data["next_observations"][idxs]),
            "terminals": tf.constant(self.data["terminals"][idxs].astype(np.float32)),
        }

    def normalize_score(self, score: float, env_name: str) -> float:
        spec = get_env_spec(env_name)
        return (score - spec["ref_min_score"]) / (spec["ref_max_score"] - spec["ref_min_score"]) * 100.0


class SequenceDataset:
    def __init__(
        self,
        hdf5_path: str,
        dataset_name: str,
        seq_len: int = 20,
        gamma: float = 1.0,
        normalize_obs: bool = True,
        normalize_reward: bool = True,
        max_trajectories: Optional[int] = None,
    ):
        self.seq_len = seq_len
        self.gamma = gamma
        self.dataset_name = dataset_name

        raw = load_d4rl_dataset(hdf5_path)
        trajectories = split_into_trajectories(raw)

        if max_trajectories is not None:
            trajectories = trajectories[:max_trajectories]

        self.obs_mean = np.mean(raw["observations"], axis=0) if normalize_obs else 0.0
        self.obs_std = np.std(raw["observations"], axis=0) + 1e-8 if normalize_obs else 1.0

        if normalize_reward:
            all_rewards = raw["rewards"]
            self.reward_mean = np.mean(all_rewards)
            self.reward_std = np.std(all_rewards) + 1e-8
        else:
            self.reward_mean = 0.0
            self.reward_std = 1.0

        all_raw_rtgs = []
        for traj in trajectories:
            all_raw_rtgs.append(compute_returns_to_go(traj["rewards"], gamma))
        self.rtg_scale = float(np.max(np.concatenate(all_raw_rtgs))) if normalize_reward else 1.0
        if self.rtg_scale == 0.0:
            self.rtg_scale = 1.0

        self.trajectories = []
        for traj in trajectories:
            obs = (traj["observations"] - self.obs_mean) / self.obs_std
            acts = traj["actions"]
            rews = (traj["rewards"] - self.reward_mean) / self.reward_std if normalize_reward else traj["rewards"]
            rtgs_raw = compute_returns_to_go(traj["rewards"], gamma)
            rtgs = rtgs_raw / self.rtg_scale if normalize_reward else rtgs_raw
            timesteps = np.arange(len(obs))
            self.trajectories.append({
                "observations": obs.astype(np.float32),
                "actions": acts.astype(np.float32),
                "rewards": rews.astype(np.float32),
                "returns_to_go": rtgs.astype(np.float32),
                "timesteps": timesteps.astype(np.int32),
            })

        self.obs_dim = raw["observations"].shape[-1]
        self.act_dim = raw["actions"].shape[-1]
        self.n_trajectories = len(self.trajectories)

        traj_lengths = [len(t["observations"]) for t in self.trajectories]
        self.traj_weights = np.array(traj_lengths, dtype=np.float64)
        self.traj_weights /= self.traj_weights.sum()

    def sample_batch(self, batch_size: int) -> Dict[str, np.ndarray]:
        obs_batch, act_batch, rew_batch, rtg_batch, ts_batch, mask_batch = [], [], [], [], [], []

        traj_idxs = np.random.choice(self.n_trajectories, size=batch_size, p=self.traj_weights)
        for ti in traj_idxs:
            traj = self.trajectories[ti]
            T = len(traj["observations"])
            si = np.random.randint(0, max(T - 1, 1))
            end = min(si + self.seq_len, T)
            length = end - si

            obs = traj["observations"][si:end]
            act = traj["actions"][si:end]
            rew = traj["rewards"][si:end]
            rtg = traj["returns_to_go"][si:end]
            ts = traj["timesteps"][si:end]

            pad = self.seq_len - length
            mask = np.concatenate([np.ones(length), np.zeros(pad)]).astype(np.float32)

            obs = np.concatenate([np.zeros((pad, self.obs_dim)), obs], axis=0) if pad > 0 else obs
            act = np.concatenate([np.zeros((pad, self.act_dim)), act], axis=0) if pad > 0 else act
            rew = np.concatenate([np.zeros(pad), rew], axis=0) if pad > 0 else rew
            rtg = np.concatenate([np.zeros(pad), rtg], axis=0) if pad > 0 else rtg
            ts = np.concatenate([np.zeros(pad, dtype=np.int32), ts], axis=0) if pad > 0 else ts

            obs_batch.append(obs)
            act_batch.append(act)
            rew_batch.append(rew)
            rtg_batch.append(rtg)
            ts_batch.append(ts)
            mask_batch.append(mask)

        return {
            "observations": np.stack(obs_batch).astype(np.float32),
            "actions": np.stack(act_batch).astype(np.float32),
            "rewards": np.stack(rew_batch).astype(np.float32),
            "returns_to_go": np.stack(rtg_batch).astype(np.float32),
            "timesteps": np.stack(ts_batch).astype(np.int32),
            "mask": np.stack(mask_batch).astype(np.float32),
        }
