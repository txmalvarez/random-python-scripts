import argparse
import tqdm
import numpy as np
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, help="Dataset root dirpath")
    parser.add_argument("--key", type=str, help="Key to use for observation")
    parser.add_argument("--output", type=str, help="Output figure filepath")
    return parser.parse_args()


def main(args):
    ds = LeRobotDataset("dummy", root=args.root)

    from_indices = ds.episode_data_index["from"].tolist()
    to_indices = ds.episode_data_index["to"].tolist()

    all_values = np.asarray([ds.hf_dataset[i][args.key].tolist() for i in tqdm.tqdm(range(len(ds)))])
    episode_value_sequence = [all_values[from_indices[i]:to_indices[i], :]  for i in range(len(from_indices))]

    print(f"all_values.shape: {all_values.shape}")
    fig, axes = plt.subplots(6, figsize=(12, 2.4 * all_values.shape[1]))
    for i in range(all_values.shape[1]):
        for k in range(len(from_indices)):
            print(f"episode_value_sequence[{k}].shape: {episode_value_sequence[k]}")
            axes[i].plot(episode_value_sequence[k], c="orange", alpha=0.1)

    plt.tight_layout()
    plt.savefig(args.output)
    plt.show()


if __name__ == "__main__":
    args = parse_args()
    main(args)

