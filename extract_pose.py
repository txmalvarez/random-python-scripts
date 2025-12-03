import argparse
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("-d", "--dataset", type=str, help="Root of the dataset to load")
    parser.add_argument("-e", "--episode_id", type=int, help="The episode index to use. Remember LeRobot starts at 0.")
    parser.add_argument("-t", "--timestamp", type=int, help="The second around which to fetch the position. Use only integer seconds.")
    parser.add_argument("-o", "--output_filepath", type=str, help="Filepath to save the position in")

    return parser.parse_args()


def main(args):
    ds = LeRobotDataset("dummy", root=args.dataset)
    idx = ds.episode_data_index["from"][args.episode_id].item() + int(ds.meta.fps) * args.timestamp
    x = ds.hf_dataset[idx]["observation.state"].numpy()
    np.save(args.output_filepath, x)
    print(f"Pose from episode {args.episode_id} at {args.timestamp}s: {x} saved in {args.output_filepath}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
