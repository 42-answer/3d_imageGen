import os
import glob
import textwrap

def convert_uav_dataset_to_kitti(src_dir, dest_dir):
    """
    Symlinks UAV dataset directories to a KITTI-compatible structure for Monodepth2.
    - expects src_dir to have folders like: drive_001/seq_01/*.png
    - maps them to dest_dir/drive_001/image_02/data/*.png
    Re-zero pads the image to 10 digits as KITTI dataloader expects.
    Generates train.txt and val.txt splits.
    """
    os.makedirs(dest_dir, exist_ok=True)
    all_frames = []

    drives = sorted(glob.glob(os.path.join(src_dir, 'drive_*')))
    for drive in drives:
        drive_name = os.path.basename(drive)
        seq_dir = os.path.join(drive, 'seq_01')
        
        if not os.path.isdir(seq_dir):
            continue

        # KITTI-like dest path
        kitti_img_dir = os.path.join(dest_dir, drive_name, "image_02", "data")
        os.makedirs(kitti_img_dir, exist_ok=True)

        images = sorted(glob.glob(os.path.join(seq_dir, '*.png')) + glob.glob(os.path.join(seq_dir, '*.jpg')))
        
        for i, img_path in enumerate(images):
            # Skip first and last frames since Monodepth needs t-1 and t+1
            if i == 0 or i == len(images) - 1:
                continue
                
            filename = os.path.basename(img_path)
            # Try extracting frame index and repadding it to 10 digits
            frame_idx = int(os.path.splitext(filename)[0])
            new_filename = f"{frame_idx:010d}.png"
            new_path = os.path.join(kitti_img_dir, new_filename)

            # Create symlink
            if not os.path.exists(new_path):
                os.symlink(os.path.abspath(img_path), os.path.abspath(new_path))
            
            # Record for splits (format: folder frame side)
            # Exclude the very first and last 11 frames to accommodate `frame-1`, `frame+1`, `frame-10`, `frame+10`
            if frame_idx > 11 and frame_idx < len(images) - 10:
                all_frames.append(f"{drive_name} {frame_idx} l")

    # Split 90% train, 10% val
    num_train = int(len(all_frames) * 0.9)
    train_frames = all_frames[:num_train]
    val_frames = all_frames[num_train:]

    splits_dir = os.path.join("uav_dataset_repo", "splits", "uav")
    os.makedirs(splits_dir, exist_ok=True)

    with open(os.path.join(splits_dir, "train_files.txt"), "w") as f:
        f.write("\n".join(train_frames) + "\n")

    with open(os.path.join(splits_dir, "val_files.txt"), "w") as f:
        f.write("\n".join(val_frames) + "\n")

    print(f"Created {len(train_frames)} training examples and {len(val_frames)} val examples at {dest_dir}")
    print(f"Splits saved in {splits_dir}")

if __name__ == "__main__":
    src = "scale_uav_dataset"
    dest = "kitti_formatted_uav_dataset"
    convert_uav_dataset_to_kitti(src, dest)
