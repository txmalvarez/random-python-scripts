from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import tqdm

BASE_PATH = "/mnt/storage/datasets/lerobot_ds/"


def main():
    # NF5 only.
    ds = LeRobotDataset("dummy", root=BASE_PATH + "20251018_by8_teleop_base_only_bottom_facing_and_diagonal")

    # Collect all positions.
    poses = [ds.hf_dataset[start_idx]["observation.state"] for start_idx in tqdm.tqdm(ds.episode_data_index["from"].tolist())]
    poses = [x for x in poses if x[2] < 1.0]

    poses = np.asarray(poses)
    nf5_mean_pose = poses.mean(axis=0)

    print(nf5_mean_pose)
    np.save("nf5_mean_pose.npy", nf5_mean_pose)

    # NF2 only.
    ds = LeRobotDataset("dummy", root=BASE_PATH + "20250904_by8_teleop_base")

    # Collect all positions.
    poses = [ds.hf_dataset[start_idx]["observation.state"] for start_idx in tqdm.tqdm(ds.episode_data_index["from"].tolist())]
    poses = [x for x in poses if x[2] >= 1.3]

    poses = np.asarray(poses)
    nf2_mean_pose = poses.mean(axis=0)

    print(nf2_mean_pose)
    np.save("nf2_mean_pose.npy", nf2_mean_pose)


if __name__ == "__main__":
    main()
