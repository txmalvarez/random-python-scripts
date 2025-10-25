import argparse
import tqdm
import numpy as np
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, help="Dataset root dirpath")
    parser.add_argument("--key", type=str, help="Key to use for observation")
    parser.add_argument("--output", type=str, help="Output figure filepath")
    return parser.parse_args()


def main(args):
    ds = LeRobotDataset("dummy", root=args.root)#, episodes=list(range(50)))

    from_indices = ds.episode_data_index["from"].tolist()
    to_indices = ds.episode_data_index["to"].tolist()

    # The data we use.
    all_gripper = np.asarray([ds.hf_dataset[i]["observation.state"][-1].tolist() for i in tqdm.tqdm(range(len(ds)))])
    all_positions = np.asarray([ds.hf_dataset[i][args.key][:3].tolist() for i in tqdm.tqdm(range(len(ds)))])
    all_euler = np.asarray([Rotation.from_quat(ds.hf_dataset[i][args.key][3:]).as_euler('xyz', degrees=True).tolist() for i in tqdm.tqdm(range(len(ds)))])

    # Flags.
    positive_y = all_positions[:, 1] > 0
    negative_y = ~positive_y

    quat_x_90 = (all_euler[:, 0] > 85) & (all_euler[:, 0] < 95)
    quat_x_m90 = (all_euler[:, 0] < -85) & (all_euler[:, 0] > -95)

    quat_y_90 = (all_euler[:, 1] > 85) & (all_euler[:, 1] < 95)
    quat_y_m90 = (all_euler[:, 1] < -85) & (all_euler[:, 1] > -95)

    gripper_closed = (all_gripper < 0.3)

    # Triggers.
    # starting_posy_x90 = (positive_y) & (quat_x_90) & gripper_closed
    # starting_posy_xm90 = (positive_y) & (quat_x_m90) & gripper_closed
    
    # starting_posy_y90 = (positive_y) & (quat_y_90) & gripper_closed
    starting_posy_ym90 = (positive_y) & (quat_y_m90) & gripper_closed

    # starting_negy_x90 = (negative_y) & (quat_x_90) & gripper_closed
    # starting_negy_xm90 = (negative_y) & (quat_x_m90) & gripper_closed
    
    # starting_negy_y90 = (negative_y) & (quat_y_90) & gripper_closed
    starting_negy_ym90 = (negative_y) & (quat_y_m90) & gripper_closed

    # Make into episode-step sequences
    episode_value_sequences = {}
    # episode_value_sequences["Pos Y & X = 90"] = [starting_posy_x90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]
    # episode_value_sequences["Pos Y & X = -90"] = [starting_posy_xm90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]

    # episode_value_sequences["Pos Y & Y = 90"] = [starting_posy_y90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]
    episode_value_sequences["Pos Y & Y = -90"] = [starting_posy_ym90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]

    # episode_value_sequences["Neg Y & X = 90"] = [starting_negy_x90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]
    # episode_value_sequences["Neg Y & X = -90"] = [starting_negy_xm90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]

    # episode_value_sequences["Neg Y & Y = 90"] = [starting_negy_y90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]
    episode_value_sequences["Neg Y & Y = -90"] = [starting_negy_ym90[from_indices[i]:to_indices[i]]  for i in range(len(from_indices))]

    # Info.
    print("Coverage:")
    has_trigger_dict = {}
    for title, sequence in episode_value_sequences.items():
        has_trigger = np.asarray([x.sum() > 0 for x in sequence]).astype(int)
        print(f"\t{title} covers {100.0 * has_trigger.sum() / len(has_trigger)}%")

        has_trigger_dict[title] = has_trigger

    # Plot.
    num_plots = len(list(episode_value_sequences.keys()))
    fig, axes = plt.subplots(num_plots, figsize=(12, 2.4 * num_plots))
    for i, (title, sequence) in enumerate(episode_value_sequences.items()):
        for k in range(len(from_indices)):
            axes[i].plot(sequence[k], c="orange", alpha=0.1)
            axes[i].set_title(title)

    plt.tight_layout()
    plt.savefig(args.output)
    # plt.show()

    # Find all frames where condition gets triggered and sample images.
    for title, sequence in episode_value_sequences.items():
        episodes_with_trigger = np.where(has_trigger_dict[title] > 0)[0]
        
        for ep_idx in episodes_with_trigger.tolist():
            episode_values = sequence[ep_idx]
            frames_with_trigger = np.where(episode_values > 0)[0]

            for frm_idx in frames_with_trigger.tolist():
                usb_cam = ds[from_indices[ep_idx] + frm_idx]["observation.images.usb_cam"].numpy().transpose((1, 2, 0))
                plt.imsave(f"images/{title}-{ep_idx}-{frm_idx}.png", usb_cam)

                # Only save the first image
                break


if __name__ == "__main__":
    args = parse_args()
    main(args)
