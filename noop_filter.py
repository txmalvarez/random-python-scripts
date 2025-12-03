from lerobot.datasets.lerobot_dataset import LeRobotDataset
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import tqdm
from matplotlib.offsetbox import OffsetImage, AnnotationBbox


def parse_args():
    parser = argparse.ArgumentParser()

    return parser.parse_args()


def add_thumbnail(ax, image_tensor, frame_index, y_pos, zoom=0.3, is_end=False):
    """
    Helper to add an image thumbnail to the plot at a specific x,y coordinate.
    """
    # Convert PyTorch tensor (C, H, W) to Numpy (H, W, C) for Matplotlib
    if isinstance(image_tensor, torch.Tensor):
        img_np = image_tensor.permute(1, 2, 0).numpy()
        
        # Ensure image is in valid range [0, 1] for floats or [0, 255] for ints
        if img_np.dtype == np.float32 or img_np.dtype == np.float64:
            img_np = np.clip(img_np, 0, 1)
        else:
            img_np = np.clip(img_np, 0, 255)
    else:
        img_np = image_tensor

    image_box = OffsetImage(img_np, zoom=zoom)
    
    # Create the annotation box anchored at (frame_index, y_pos)
    x_offset = 80 if is_end else -80
    ab = AnnotationBbox(
        image_box, 
        (frame_index, y_pos),
        xybox=(x_offset, 80), # Shift image slightly up relative to the anchor point
        xycoords='data',
        boxcoords="offset points",
        arrowprops=dict(arrowstyle="->")
    )
    ax.add_artist(ab)

def render(dataset, episode_ids, scores, starts, ends):
    """
    Renders a graph of the scores, one graph per episode. 
    Adds vertical bars and thumbnails for starts/ends.
    """
    num_episodes = len(episode_ids)
    
    # Create subplots (handle single episode case by ensuring axes is a list)
    fig, axes = plt.subplots(num_episodes, 1, figsize=(18, 6 * num_episodes), sharex=False)
    if num_episodes == 1:
        axes = [axes]

    for i, ep_id in enumerate(episode_ids):
        ax = axes[i]
        
        # Retrieve data corresponding to the current iteration index
        current_scores = scores[i]
        
        # Extract scalar values from arrays if necessary (handling np.nonzero output)
        start_local_idx = starts[i].item() if isinstance(starts[i], (np.ndarray, torch.Tensor)) else starts[i]
        end_local_idx = ends[i].item() if isinstance(ends[i], (np.ndarray, torch.Tensor)) else ends[i]

        # Get global indices to fetch images from the dataset
        episode_from_index = dataset.episode_data_index["from"][ep_id].item()
        episode_to_index = dataset.episode_data_index["to"][ep_id].item()
        ep_length = episode_to_index - episode_from_index
        global_start_idx = episode_from_index + start_local_idx
        global_end_idx = episode_from_index + end_local_idx

        # --- Plotting Scores ---
        ax.plot(current_scores, label="Activity Score (1=Moving, 0=NoOp)", color='steelblue')
        
        # --- Vertical Bars ---
        ax.axvline(x=start_local_idx, color='green', linestyle='--', linewidth=2, label='Start')
        ax.axvline(x=end_local_idx, color='red', linestyle='--', linewidth=2, label='End')

        # --- Thumbnails ---
        try:
            # Fetch images. Key "observation.images.head_cam_left" is specific to the prompt request.
            # We access the dataset by global index.
            start_img = dataset[global_start_idx]["observation.images.head_cam_left"]
            end_img = dataset[global_end_idx]["observation.images.head_cam_left"]

            # Add thumbnails slightly above the score line (y=1.0)
            add_thumbnail(ax, start_img, start_local_idx, 1.0, zoom=0.25, is_end=False)
            add_thumbnail(ax, end_img, end_local_idx, 1.0, zoom=0.25, is_end=True)
        except KeyError:
            print(f"Warning: 'observation.images.head_cam_left' not found in episode {ep_id}")
        except IndexError:
             print(f"Warning: Index out of bounds for episode {ep_id}")

        # --- Formatting ---
        ax.set_title(f"Episode ID: {ep_id} (Start frames removed: {start_local_idx}, End frames removed: {ep_length - end_local_idx})")
        ax.set_ylabel("Activity")
        ax.set_ylim(-0.1, 1.5) # Give space for the images at the top
        if i == num_episodes - 1:
            ax.set_xlabel("Frame Index (Local)")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("noop_filter.png", dpi=150)
    plt.close(fig)


NOOP_MAX_VALUE = 1e-2
def is_noop(action):
    action = action.squeeze().numpy()
    conditions = np.asarray([x < NOOP_MAX_VALUE for x in action])
    return int(conditions.all())


def compute_activity_scores(dataset, episode_from_index, episode_to_index):
    scores = [
        is_noop(dataset.hf_dataset[i]["action"] - dataset.hf_dataset[i]["observation.state"])
        for i in range(episode_from_index, episode_to_index + 1)
    ]
    return scores


def main(args):
    dataset = LeRobotDataset("dummy", root="/mnt/storage/datasets/lerobot_ds/20251110_by8_incremental_012_lerobot")
    episode_ids = list(range(10))
    scores = []
    starts = []
    ends = []

    for ep_id in tqdm.tqdm(episode_ids):
        episode_from_index = dataset.episode_data_index["from"][ep_id].item()
        episode_to_index = dataset.episode_data_index["to"][ep_id].item()

        activity_scores = compute_activity_scores(dataset, episode_from_index, episode_to_index)

        non_zeros = np.nonzero(activity_scores)
        start = int(non_zeros[0][0])
        end = int(non_zeros[0][-1])

        scores.append(activity_scores)
        starts.append(start)
        ends.append(end)

    render(dataset, episode_ids, scores, starts, ends)


if __name__ == "__main__":
    args = parse_args()
    main(args)
