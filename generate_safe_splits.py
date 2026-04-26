import os
import glob
import textwrap

def generate_safe_splits(src_dir, dest_dir):
    """
    Generates train.txt and val.txt splits.
    It skips the first and last frame for each sequence since the DataLoader looks at t-1 and t+1.
    """
    all_frames = []

    drives = sorted(glob.glob(os.path.join(src_dir, 'drive_*')))
    for drive in drives:
        drive_name = os.path.basename(drive)
        kitti_img_dir = os.path.join(dest_dir, drive_name, "image_02", "data")
        
        if not os.path.isdir(kitti_img_dir):
            continue

        images = sorted(glob.glob(os.path.join(kitti_img_dir, '*.png')))
        if len(images) < 3:
            continue
            
        frame_indices = sorted([int(os.path.splitext(os.path.basename(img))[0]) for img in images])
        
        # skip first 10 and last 10 to prevent frame offset failures since default is [0, -10, 10]
        safe_indices = frame_indices[10:-10]
        
        for frame_idx in safe_indices:
            all_frames.append(f"{drive_name} {frame_idx:010d} l")

    # Split 90% train, 10% val
    num_train = int(len(all_frames) * 0.9)
    train_frames = all_frames[:num_train]
    val_frames = all_frames[num_train:]

    splits_dir = os.path.join("uav_dataset_repo", "splits", "UAV")
    os.makedirs(splits_dir, exist_ok=True)

    with open(os.path.join(splits_dir, "train_files.txt"), "w") as f:
        f.write("\n".join(train_frames) + "\n")

    with open(os.path.join(splits_dir, "val_files.txt"), "w") as f:
        f.write("\n".join(val_frames) + "\n")

    print(f"Created {len(train_frames)} training examples and {len(val_frames)} val examples.")
    print(f"Splits saved in {splits_dir}")

if __name__ == "__main__":
    src = "scale_uav_dataset"
    dest = "kitti_formatted_uav_dataset"
    generate_safe_splits(src, dest)
