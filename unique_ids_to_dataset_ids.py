import json
import os


def main():
    # Reference episodes.
    reference_episodes = None
    with open("other_datasets/20251104_by8_teleop_bottom_facing_multiple_height_lane_with_dagger/meta/episodes.jsonl", "r") as f:
        reference_episodes = {json.loads(line)["episode_unique_id"] for line in f.readlines(): }


