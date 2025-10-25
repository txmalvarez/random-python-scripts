import json
import os


def main():
    # Reference episodes.
    episodes = None
    with open("output_toy_only_two_lane_700/meta-2/episodes.jsonl", "r") as f:
        episodes = [json.loads(line)["episode_unique_id"] for line in f.readlines()]
    
    # Check overlap in each dataset.
    datasets = [
        "20250710_data_sharing_teleop_filtered_head_split/Lerobot_PI_Teleop_Data_Cleaned",
        "20250723_data_sharing_toy_unique_ep_id/20250723_lerobot_data_toy",
        "20250723_lerobot_2k_data",

        "dagger/20250814_lerobot_dagger_001",
        "dagger/20250821_lerobot_pi_toy_dagger",
        "lerobot_toy_env_aug08_2025",
        "lerobot_toy_env_aug14_dagger_2025_fixed",
        "lerobot_data_toy_env_aug19_incremental",
        "lerobot_toy_env_aug21_dagger_only",
        "lerobot_toy_env_aug21_two_lanes",
        "lerobot_toy_env_aug26_dagger_incremental",
        "lerobot_toy_env_aug26_two_lanes_incremental",
        "lerobot_toy_env_jul25_2025",
        "lerobot_toy_env_jul30_2025/20250730_data_increment_0001",
        # "20250707_data_sharing_toy_env", <- doesn't have unique ids
        # "20250711_new_toy_teleop_lerobot", <- doesn't have unique ids
        # "20250714_10h_new_toy_env_teleop", <- doesn't have unique ids

    ]

    datasets = [
        "lerobot_toy_env_aug21_two_lanes",
        "lerobot_toy_env_aug26_dagger_incremental",
        "lerobot_toy_env_aug26_two_lanes_incremental",
    ]

    cumulative_episodes_found = []
    for ds_name in datasets:
        if not os.path.isdir(ds_name) or not os.path.isfile(ds_name + "/meta/episodes.jsonl"):
            print(f"{ds_name} unavailable.")
            continue
        
        print(f"Treating: '{ds_name}':")
        ds_episodes = []
        try:
            with open(f"{ds_name}/meta/episodes.jsonl", "r") as f:
                ds_episodes = [json.loads(line)["episode_unique_id"] for line in f.readlines()]
        except KeyError as e:
            # Try different spelling that got changed after.
            with open(f"{ds_name}/meta/episodes.jsonl", "r") as f:
                ds_episodes = [json.loads(line)["episode_id"] for line in f.readlines()]
        
        overlap_episodes = [x for x in episodes if x in ds_episodes]

        len_pre_add = len(cumulative_episodes_found)
        cumulative_episodes_found.extend(overlap_episodes)
        cumulative_episodes_found = list(set(cumulative_episodes_found))
        len_post_add = len(cumulative_episodes_found)

        print(f"\tFound {len_post_add - len_pre_add} new (unique) episodes.")
        print(f"\t -> total is now {len(cumulative_episodes_found)}")
        print(f"\t -> {len(overlap_episodes) - (len_post_add - len_pre_add)} were already in the set.")

        number_found = len(overlap_episodes)
        print(f"\t% of 700 in dataset: {number_found / len(episodes) * 100:.2f}%")

        number_found = len([x for x in ds_episodes if x in episodes])
        print(f"\t% of dataset in 700: {number_found / len(ds_episodes) * 100:.2f}%")

    cumulative_episodes_found = set(cumulative_episodes_found)
    overlap_episodes = [x for x in episodes if x in cumulative_episodes_found]
    number_found = len(overlap_episodes)
    print(f"% of (unique) 700 in all datasets: {number_found / len(episodes) * 100:.2f}%")

    unmatched_episodes = [x for x in episodes if x not in cumulative_episodes_found]
    print("Missing episodes:")
    _ = [print(f"\t{x}") for x in unmatched_episodes]


if __name__ == "__main__":
    main()
