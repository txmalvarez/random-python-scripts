import json
import os


def main():
    # Reference episodes.    
    ref_datasets = [
        "lerobot_toy_env_aug21_two_lanes",
        "lerobot_toy_env_aug26_dagger_incremental",
        "lerobot_toy_env_aug26_two_lanes_incremental",
    ]

    episodes = []
    cumulative_episodes_found = []
    for ds_name in ref_datasets:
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
        
        non_overlap_episodes = [x for x in ds_episodes if x not in episodes]

        len_pre_add = len(cumulative_episodes_found)
        cumulative_episodes_found.extend(non_overlap_episodes)
        cumulative_episodes_found = list(set(cumulative_episodes_found))
        len_post_add = len(cumulative_episodes_found)

        print(f"\tFound {len_post_add - len_pre_add} new (unique) episodes.")
        print(f"\t -> total is now {len(cumulative_episodes_found)}")
        print(f"\t -> {len(non_overlap_episodes) - (len_post_add - len_pre_add)} were already in the set.")
    episodes = cumulative_episodes_found

    

if __name__ == "__main__":
    main()
