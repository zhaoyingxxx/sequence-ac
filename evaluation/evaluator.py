import numpy as np
from typing import Dict, Any, Optional
from data.dataset import get_env_spec


ENV_ID_MAP = {
    "hopper": "Hopper-v5",
    "halfcheetah": "HalfCheetah-v5",
    "walker2d": "Walker2d-v5",
    "ant": "Ant-v5",
}


def _make_mujoco_env(env_name: str, max_episode_steps: int):
    import gymnasium as gym
    env_id = ENV_ID_MAP.get(env_name)
    if env_id is None:
        raise ValueError(f"No gymnasium env mapping for: {env_name}")
    return gym.make(env_id, max_episode_steps=max_episode_steps)


class MockEnv:
    """
    Fallback: replays dataset transitions when MuJoCo is unavailable.
    NOTE: reward/next_obs are dataset-fixed, action is ignored.
    """
    def __init__(self, dataset_data: Dict[str, np.ndarray], env_name: str, max_episode_steps: int = 1000):
        self.observations = dataset_data["observations"]
        self.rewards = dataset_data["rewards"]
        self.terminals = dataset_data["terminals"]
        self.timeouts = dataset_data.get("timeouts", np.zeros(len(self.rewards), dtype=bool))
        self.max_episode_steps = max_episode_steps
        self._episode_starts = self._find_episode_starts()
        self._ep_start_idx = 0
        self._step_in_ep = 0

    def _find_episode_starts(self):
        starts = [0]
        for i in range(len(self.terminals)):
            if self.terminals[i] or self.timeouts[i]:
                if i + 1 < len(self.terminals):
                    starts.append(i + 1)
        return starts

    def reset(self):
        ep_idx = np.random.randint(0, len(self._episode_starts))
        self._ep_start_idx = self._episode_starts[ep_idx]
        self._step_in_ep = 0
        return self.observations[self._ep_start_idx].copy(), {}

    def step(self, action: np.ndarray):
        idx = min(self._ep_start_idx + self._step_in_ep, len(self.rewards) - 1)
        reward = float(self.rewards[idx])
        done = bool(self.terminals[idx]) or bool(self.timeouts[idx])
        self._step_in_ep += 1
        truncated = self._step_in_ep >= self.max_episode_steps
        next_idx = min(idx + 1, len(self.observations) - 1)
        return self.observations[next_idx].copy(), reward, done, truncated, {}

    def close(self):
        pass


class OfflineEvaluator:
    def __init__(
        self,
        env_name: str,
        dataset_data: Dict[str, np.ndarray],
        n_eval_episodes: int = 10,
        max_episode_steps: int = 1000,
        use_mujoco: bool = True,
        obs_mean: Optional[np.ndarray] = None,
        obs_std: Optional[np.ndarray] = None,
        reward_mean: float = 0.0,
        reward_std: float = 1.0,
        rtg_scale: float = 1.0,
    ):
        self.env_name = env_name
        self.n_eval_episodes = n_eval_episodes
        self.env_spec = get_env_spec(env_name)
        self.obs_mean = obs_mean
        self.obs_std = obs_std
        self.reward_mean = reward_mean
        self.reward_std = reward_std
        self.rtg_scale = rtg_scale if rtg_scale > 0 else 1.0

        self.use_mujoco = False
        if use_mujoco:
            try:
                self.env = _make_mujoco_env(env_name, max_episode_steps)
                self.use_mujoco = True
                print(f"[Evaluator] Using real MuJoCo env: {ENV_ID_MAP[env_name]}")
            except Exception as e:
                print(f"[Evaluator] MuJoCo unavailable ({e}), falling back to MockEnv")
                self.env = MockEnv(dataset_data, env_name, max_episode_steps)
        else:
            print(f"[Evaluator] Using MockEnv (dataset replay)")
            self.env = MockEnv(dataset_data, env_name, max_episode_steps)

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        if self.obs_mean is not None and self.obs_std is not None:
            return (obs - self.obs_mean) / self.obs_std
        return obs

    def _normalize_reward(self, reward: float) -> float:
        return (reward - self.reward_mean) / self.reward_std

    def evaluate(self, trainer, target_return: float = 1.0) -> Dict[str, float]:
        episode_returns = []
        episode_lengths = []

        for ep in range(self.n_eval_episodes):
            raw_obs, _ = self.env.reset()
            obs = self._normalize_obs(raw_obs)

            total_return = 0.0
            length = 0
            done = False
            truncated = False

            context_obs, context_acts, context_rews, context_rtgs, context_ts = [], [], [], [], []
            current_rtg = target_return

            while not (done or truncated):
                predict_kwargs = {}
                alg_name = trainer.algorithm_name.lower()

                if "dt" in alg_name or "decision" in alg_name:
                    predict_kwargs = {
                        "context_obs": np.array(context_obs) if context_obs else None,
                        "context_acts": np.array(context_acts) if context_acts else None,
                        "context_rtgs": np.array(context_rtgs) if context_rtgs else None,
                        "context_ts": np.array(context_ts) if context_ts else None,
                        "target_return": current_rtg,
                    }
                elif "tt" in alg_name or "trajectory" in alg_name:
                    predict_kwargs = {
                        "context_obs": np.array(context_obs) if context_obs else None,
                        "context_acts": np.array(context_acts) if context_acts else None,
                        "context_rews": np.array(context_rews) if context_rews else None,
                        "context_ts": np.array(context_ts) if context_ts else None,
                    }

                action = trainer.predict_action(obs, **predict_kwargs)
                raw_next_obs, reward, done, truncated, _ = self.env.step(action)
                next_obs = self._normalize_obs(raw_next_obs)

                norm_reward = self._normalize_reward(reward)
                context_obs.append(obs.copy())
                context_acts.append(action.copy())
                context_rews.append(norm_reward)
                context_rtgs.append(current_rtg)
                context_ts.append(length)
                current_rtg = current_rtg - reward / self.rtg_scale

                obs = next_obs
                total_return += reward
                length += 1

            episode_returns.append(total_return)
            episode_lengths.append(length)

        mean_return = float(np.mean(episode_returns))
        std_return = float(np.std(episode_returns))
        normalized = (mean_return - self.env_spec["ref_min_score"]) / (
            self.env_spec["ref_max_score"] - self.env_spec["ref_min_score"]
        ) * 100.0

        return {
            "mean_return": mean_return,
            "std_return": std_return,
            "normalized_score": normalized,
            "mean_episode_length": float(np.mean(episode_lengths)),
            "n_episodes": self.n_eval_episodes,
            "eval_mode": "mujoco" if self.use_mujoco else "mock",
        }

    def close(self):
        self.env.close()
