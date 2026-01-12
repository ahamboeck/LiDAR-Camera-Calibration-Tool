import open3d as o3d
import sys
import os

def convert_pcd(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return

    print(f"Reading {input_path} with Tensor API...")
    # Load using Tensor API
    pcd = o3d.t.io.read_point_cloud(input_path)
    
    # Check if cloud is empty
    num_points = pcd.point.positions.shape[0]
    if num_points == 0:
        print("Cloud is empty.")
        return

    # Correct way to check attributes in Tensor API
    print("Attributes found:")
    for key in pcd.point:
        print(f" - {key}")

    print(f"Loaded {num_points} points.")
    print(f"Saving to {output_path} (ASCII)...")

    # Write as ASCII
    # Note: write_ascii=True is critical here
    o3d.t.io.write_point_cloud(output_path, pcd, write_ascii=True)
    print("Done! You can now use this file in your calibration script.")

if __name__ == "__main__":
    if len(sys.argv) == 3:
        convert_pcd(sys.argv[1], sys.argv[2])
    else:
        print("Usage: python convert_to_ascii.py <input_binary.pcd> <output_ascii.pcd>")