import os
import torch
import lerobot
import numpy as np
import matplotlib.pyplot as plt

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    # Load each dataset individually and extract the force information.
    datasets = [
        "20250927_by8_incremental_004_dagger_lerobot",
        "20250928_by8_incremental_005_dagger_lerobot",
        "20250930_by8_incremental_006_dagger_lerobot",
        "20251003_by8_incremental_007_dagger_lerobot",
        "20251003_by8_incremental_008_dagger_lerobot",
        "20251003_by8_incremental_009_dagger_lerobot",

        "20250911_by8_incremental_001_lerobot",
        "20250917_by8_incremental_002_lerobot",
        "20250926_by8_incremental_003_lerobot",

        "Lerobot_PI_Teleop_Data_Cleaned",
        "20250723_lerobot_data_toy",
        "lerobot_toy_env_jul25_2025",
        "20250730_data_increment_0001",
        "lerobot_toy_env_aug08_2025",
        "20250813_lerobot_by8_data_collection",
        "lerobot_toy_env_aug14_dagger_2025_fixed",
        "lerobot_data_toy_env_aug19_incremental",
        "lerobot_toy_env_aug21_dagger_only",
        "lerobot_toy_env_aug21_two_lanes",
        "lerobot_toy_env_aug26_two_lanes_incremental",
        "lerobot_toy_env_aug26_dagger_incremental",
        "20250904_extra_merged_lerobot",
        "20250904_by8_teleop_base",
        "20250814_lerobot_dagger_001",
        "20250926_by8_only_bottom",        
    ]

    base_path = "/mnt/storage/datasets/lerobot_ds/"

    force_values = {}

    for ds_name in datasets:
        ds_path = base_path + ds_name

        if not os.path.isdir(ds_path):
            print(f"{ds_path} is not a valid folder.")
            continue
        
        print(f"Treating: '{ds_name}'...")
        ds = LeRobotDataset("dummy", root=ds_path)
        forces = np.asarray([x["observation.force"] for x in ds.hf_dataset])

        fig, axes = plt.subplots((3), figsize=(8, 3 * 3))
        axes[0].hist(forces[:, 0], 100)
        axes[1].hist(forces[:, 4], 100)
        axes[2].hist(forces[:, 5], 100)
        plt.title(f"{ds_name} - Force values histogram")
        plt.tight_layout()
        plt.savefig(f"hists/{ds_name}_force_hists")

if __name__ == "__main__":
    main()
