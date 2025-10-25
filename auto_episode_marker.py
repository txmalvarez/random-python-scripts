import json
import argparse
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-filepath", type=str, help="Output filepath for the JSON annotation file")
    parser.add_argument("--include-flipped", action="store_true", help="Flag to include flipped episodes")
    parser.parse_args()


def main():
    normal_episodes = [] # Feed with objects: {"episode_id": [], "episode_unique_id": [], "start_frame": []}
    flipped_episodes = []

    with open(args.output_filepath, "w") as f:
        json.dump({"normal_episodes": normal_episodes, "flipped_episodes": flipped_episodes}, f)


if __name__ == "__main__":
    main()
