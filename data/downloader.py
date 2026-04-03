import os
import urllib.request
import numpy as np

D4RL_URLS = {
    "hopper-medium-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/hopper_medium_v2.hdf5",
    "hopper-medium-expert-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/hopper_medium_expert_v2.hdf5",
    "hopper-expert-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/hopper_expert_v2.hdf5",
    "halfcheetah-medium-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/halfcheetah_medium_v2.hdf5",
    "halfcheetah-medium-expert-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/halfcheetah_medium_expert_v2.hdf5",
    "walker2d-medium-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/walker2d_medium_v2.hdf5",
    "walker2d-medium-expert-v2": "https://huggingface.co/datasets/jat-project/d4rl/resolve/main/walker2d_medium_expert_v2.hdf5",
}

OFFLINE_RL_D4RL_URLS = {
    "hopper-medium-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium-v2.hdf5",
    "hopper-medium-expert-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium_expert-v2.hdf5",
    "hopper-expert-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_expert-v2.hdf5",
    "halfcheetah-medium-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/halfcheetah_medium-v2.hdf5",
    "halfcheetah-medium-expert-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/halfcheetah_medium_expert-v2.hdf5",
    "walker2d-medium-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/walker2d_medium-v2.hdf5",
    "walker2d-medium-expert-v2": "https://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/walker2d_medium_expert-v2.hdf5",
}


def list_available_datasets():
    return list(D4RL_URLS.keys())


def download_d4rl_dataset(dataset_name: str, save_dir: str = "data/raw") -> str:
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{dataset_name}.hdf5")

    if os.path.exists(save_path):
        print(f"[Downloader] Dataset already exists: {save_path}")
        return save_path

    urls_to_try = []
    if dataset_name in OFFLINE_RL_D4RL_URLS:
        urls_to_try.append(OFFLINE_RL_D4RL_URLS[dataset_name])
    if dataset_name in D4RL_URLS:
        urls_to_try.append(D4RL_URLS[dataset_name])

    if not urls_to_try:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(D4RL_URLS.keys())}")

    for url in urls_to_try:
        try:
            print(f"[Downloader] Downloading {dataset_name} from {url}")
            urllib.request.urlretrieve(url, save_path, _progress_hook)
            print(f"\n[Downloader] Saved to {save_path}")
            return save_path
        except Exception as e:
            print(f"\n[Downloader] Failed from {url}: {e}")
            if os.path.exists(save_path):
                os.remove(save_path)

    raise RuntimeError(f"Failed to download dataset: {dataset_name} from all sources.")


def _progress_hook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        print(f"\r  Progress: {pct:.1f}% ({downloaded // 1024 // 1024}MB / {total_size // 1024 // 1024}MB)", end="")
    else:
        print(f"\r  Downloaded: {downloaded // 1024 // 1024}MB", end="")
