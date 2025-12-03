import json
import os


def main():
    # Reference episodes.
    reference_episodes = None
    reference_dataset = "other_datasets/20251104_by8_teleop_bottom_facing_multiple_height_lane_with_dagger"
    with open(reference_dataset + "/meta/episodes.jsonl", "r") as f:
        reference_episodes_ds_ids = {json.loads(line)["episode_unique_id"]: json.loads(line)["episode_index"] for line in f.readlines()}
        reference_episodes = list(reference_episodes_ds_ids.keys())
    
    # Check overlap in each dataset.
    datasets = [
        "other_datasets/20250926_by8_only_bottom",
        "dagger_metas/20250927_by8_incremental_004_dagger_lerobot",
        "dagger_metas/20250928_by8_incremental_005_dagger_lerobot",
        "dagger_metas/20250930_by8_incremental_006_dagger_lerobot",
        "dagger_metas/20251003_by8_incremental_007_dagger_lerobot",
        "dagger_metas/20251017_by8_incremental_009_dagger_lerobot",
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

        cumulative_episodes_found.extend(ds_episodes)
        cumulative_episodes_found = list(set(cumulative_episodes_found))

    cumulative_episodes_found = set(cumulative_episodes_found)
    unmatched_episodes = [x for x in reference_episodes if x not in cumulative_episodes_found]
    missing_ratio = 100 * len(unmatched_episodes) / len(reference_episodes)
    print(f"{missing_ratio:.2f}% of the episode of the reference dataset were NOT found in the given dataset list.")
    
    with open("unmatched_unique_ids.txt", "w") as f:
        [f.write(f"{x}\n") for x in unmatched_episodes]
    
    with open("unmatched_ids.txt", "w") as f:
        [f.write(f"{reference_episodes_ds_ids[x]}\n") for x in unmatched_episodes]


if __name__ == "__main__":
    main()
