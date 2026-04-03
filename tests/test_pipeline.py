#!/usr/bin/env python3
"""
Quick smoke test - validates entire pipeline without downloading real datasets.
Generates synthetic data to test all algorithms end-to-end.
"""
import os
import sys
import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def create_synthetic_dataset(path: str, n_transitions: int = 5000, obs_dim: int = 11, act_dim: int = 3):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.random.seed(0)
    observations = np.random.randn(n_transitions, obs_dim).astype(np.float32)
    actions = np.clip(np.random.randn(n_transitions, act_dim), -1, 1).astype(np.float32)
    rewards = np.random.randn(n_transitions).astype(np.float32)
    terminals = np.zeros(n_transitions, dtype=bool)
    terminals[np.arange(99, n_transitions, 100)] = True
    timeouts = np.zeros(n_transitions, dtype=bool)
    next_observations = np.concatenate([observations[1:], observations[-1:]], axis=0)

    with h5py.File(path, "w") as f:
        f.create_dataset("observations", data=observations)
        f.create_dataset("actions", data=actions)
        f.create_dataset("rewards", data=rewards)
        f.create_dataset("terminals", data=terminals)
        f.create_dataset("timeouts", data=timeouts)
        f.create_dataset("next_observations", data=next_observations)

    print(f"[Test] Synthetic dataset created: {path} ({n_transitions} transitions)")


def test_all_algorithms():
    dataset_path = "data/raw/test-synthetic-v0.hdf5"
    create_synthetic_dataset(dataset_path)

    print("\n[Test] Testing D4RLDataset...")
    from data.dataset import D4RLDataset, SequenceDataset
    d4rl_ds = D4RLDataset(dataset_path, "test-synthetic-v0", normalize_obs=True)
    batch = d4rl_ds.sample_batch(32)
    assert batch["observations"].shape == (32, 11), f"Expected (32,11), got {batch['observations'].shape}"
    print("[Test] D4RLDataset OK")

    print("[Test] Testing SequenceDataset...")
    seq_ds = SequenceDataset(dataset_path, "test-synthetic-v0", seq_len=10, normalize_obs=True)
    seq_batch = seq_ds.sample_batch(16)
    assert seq_batch["observations"].shape == (16, 10, 11)
    assert seq_batch["actions"].shape == (16, 10, 3)
    print("[Test] SequenceDataset OK")

    base_config = {"obs_dim": 11, "act_dim": 3}
    results = {}

    print("\n[Test] Testing BC...")
    from algorithms.offline_rl.bc import BCTrainer
    bc = BCTrainer({**base_config, "hidden_dims": [64, 64], "lr": 3e-4, "algorithm_name": "bc"}, d4rl_ds)
    for _ in range(3):
        m = bc.train_step(d4rl_ds.sample_batch(32))
    obs = np.random.randn(11).astype(np.float32)
    act = bc.predict_action(obs)
    assert act.shape == (3,), f"BC action shape wrong: {act.shape}"
    results["bc"] = float(m["bc_loss"])
    print(f"[Test] BC OK | loss={m['bc_loss']:.4f}")

    print("[Test] Testing Decision Transformer...")
    from algorithms.sequence_models.decision_transformer import DecisionTransformerTrainer
    dt_config = {**base_config, "embed_dim": 32, "num_heads": 2, "num_layers": 2, "seq_len": 10,
                 "dropout": 0.0, "lr": 1e-4, "max_timestep": 1000, "algorithm_name": "dt"}
    dt = DecisionTransformerTrainer(dt_config, seq_ds)
    for _ in range(3):
        m = dt.train_step(seq_ds.sample_batch(8))
    act = dt.predict_action(obs)
    assert act.shape == (3,), f"DT action shape wrong: {act.shape}"
    results["dt"] = float(m["dt_loss"])
    print(f"[Test] DT OK | loss={m['dt_loss']:.4f}")

    print("[Test] Testing Trajectory Transformer...")
    from algorithms.sequence_models.trajectory_transformer import TrajectoryTransformerTrainer
    tt_config = {**base_config, "embed_dim": 32, "num_heads": 2, "num_layers": 2, "seq_len": 10,
                 "dropout": 0.0, "lr": 1e-4, "max_timestep": 1000, "algorithm_name": "tt"}
    tt = TrajectoryTransformerTrainer(tt_config, seq_ds)
    for _ in range(3):
        m = tt.train_step(seq_ds.sample_batch(8))
    act = tt.predict_action(obs)
    assert act.shape == (3,), f"TT action shape wrong: {act.shape}"
    results["tt"] = float(m["tt_loss"])
    print(f"[Test] TT OK | loss={m['tt_loss']:.4f}")

    print("[Test] Testing CQL...")
    from algorithms.offline_rl.cql import CQLTrainer
    cql = CQLTrainer({**base_config, "hidden_dims": [64, 64], "lr": 3e-4, "cql_alpha": 1.0,
                      "cql_n_actions": 4, "gamma": 0.99, "tau": 0.005, "algorithm_name": "cql"}, d4rl_ds)
    for _ in range(3):
        m = cql.train_step(d4rl_ds.sample_batch(32))
    act = cql.predict_action(obs)
    assert act.shape == (3,)
    results["cql"] = float(m["critic_loss"])
    print(f"[Test] CQL OK | critic_loss={m['critic_loss']:.4f}")

    print("[Test] Testing IQL...")
    from algorithms.offline_rl.iql import IQLTrainer
    iql = IQLTrainer({**base_config, "hidden_dims": [64, 64], "lr": 3e-4, "gamma": 0.99, "tau": 0.005,
                      "iql_tau": 0.7, "beta": 3.0, "algorithm_name": "iql"}, d4rl_ds)
    for _ in range(3):
        m = iql.train_step(d4rl_ds.sample_batch(32))
    act = iql.predict_action(obs)
    assert act.shape == (3,)
    results["iql"] = float(m["vf_loss"])
    print(f"[Test] IQL OK | vf_loss={m['vf_loss']:.4f}")

    print("[Test] Testing TD3+BC...")
    from algorithms.offline_rl.td3bc import TD3BCTrainer
    td3bc = TD3BCTrainer({**base_config, "hidden_dims": [64, 64], "lr": 3e-4, "gamma": 0.99,
                          "tau": 0.005, "alpha": 2.5, "policy_noise": 0.2, "noise_clip": 0.5,
                          "policy_freq": 2, "algorithm_name": "td3bc"}, d4rl_ds)
    for _ in range(3):
        m = td3bc.train_step(d4rl_ds.sample_batch(32))
    act = td3bc.predict_action(obs)
    assert act.shape == (3,)
    results["td3bc"] = float(m["critic_loss"])
    print(f"[Test] TD3+BC OK | critic_loss={m['critic_loss']:.4f}")

    print("\n[Test] Testing MockEnv evaluator...")
    from evaluation.evaluator import OfflineEvaluator
    from data.dataset import load_d4rl_dataset
    raw_data = load_d4rl_dataset(dataset_path)
    evaluator = OfflineEvaluator("hopper", raw_data, n_eval_episodes=2, max_episode_steps=50)
    bc.algorithm_name = "bc"
    eval_result = evaluator.evaluate(bc)
    assert "mean_return" in eval_result
    assert "normalized_score" in eval_result
    print(f"[Test] Evaluator OK | mean_return={eval_result['mean_return']:.2f}")

    print("\n[Test] Testing AnalysisReporter...")
    import json, os
    os.makedirs("results/logs", exist_ok=True)
    dummy_summary = {
        "experiment_name": "test_experiment",
        "dataset_name": "test-synthetic-v0",
        "comparison": {
            alg: {
                "normalized_score": float(np.random.uniform(20, 80)),
                "mean_return": float(np.random.uniform(100, 500)),
                "std_return": float(np.random.uniform(10, 50)),
                "train_time_seconds": float(np.random.uniform(10, 60)),
                "train_metrics": {},
            }
            for alg in ["bc", "dt", "tt", "iql", "td3bc"]
        }
    }
    with open("results/logs/test_experiment_comparison_summary.json", "w") as f:
        json.dump(dummy_summary, f)

    from evaluation.analysis_reporter import AnalysisReporter
    reporter = AnalysisReporter()
    reporter.plot_normalized_scores(dummy_summary)
    reporter.generate_markdown_report(dummy_summary)
    print("[Test] AnalysisReporter OK")

    print(f"\n{'='*50}")
    print("ALL TESTS PASSED")
    print(f"{'='*50}")
    print("\nAlgorithm loss values (first 3 steps):")
    for alg, loss in results.items():
        print(f"  {alg:10s}: {loss:.6f}")

    return True


if __name__ == "__main__":
    success = test_all_algorithms()
    sys.exit(0 if success else 1)
