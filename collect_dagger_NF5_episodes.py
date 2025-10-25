import os, json, tqdm


def main():
    datasets = [
        # "20250927_by8_incremental_004_dagger_lerobot",
        # "20250928_by8_incremental_005_dagger_lerobot",
        # "20250930_by8_incremental_006_dagger_lerobot",
        # "20251003_by8_incremental_007_dagger_lerobot",
        # "20251008_by8_incremental_008_dagger_lerobot",
        "20251017_by8_incremental_009_dagger_lerobot",
    ]

    all_episodes = []
    for ds in datasets:
        ds_episodes = []
        with open(f"dagger_metas/{ds}/meta/episodes.jsonl") as f:
            ds_episodes = [json.loads(line)["episode_unique_id"] for line in f.readlines()]

        all_episodes.extend(ds_episodes)

    with open("nf2_dagger_episodes.txt", "w") as f:
        for ep in all_episodes:
            f.write(f"{ep}\n")


if __name__ == "__main__":
    main()
