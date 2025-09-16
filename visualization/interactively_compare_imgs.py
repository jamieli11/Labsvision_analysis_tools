#!/usr/bin/env python3

"""
Interactive Image Comparison Tool

Side-by-side comparison of images from two folders with keyboard navigation.
Automatically finds matching files and displays them in a vertical layout.

Usage:
  python interactively_compare_imgs.py folder1 folder2 --save-dir output

Controls:
  Navigation: Arrow keys, n/p, space
  Actions: s (save), i (info), h (help)
  Exit: q or ESC
"""

import cv2
import os
import numpy as np
from pathlib import Path
import argparse


class InteractiveImageComparator:
    def __init__(self, folder1, folder2, save_dir="comparisons"):
        self.folder1 = Path(folder1)
        self.folder2 = Path(folder2)
        self.save_dir = Path(save_dir)

        self.images1 = self.get_image_files(self.folder1)
        self.images2 = self.get_image_files(self.folder2)
        self.common_files = self.find_common_files()

        if not self.common_files:
            raise ValueError("No common image files found between folders")

        self.current_index = 0
        self.window_name = "Image Comparison"

        print(f"Found {len(self.common_files)} common images")
        print(f"Folder 1: {self.folder1}")
        print(f"Folder 2: {self.folder2}")

    def get_image_files(self, folder):
        """Get all image files from folder"""
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        image_files = {}

        for ext in extensions:
            for img_file in folder.glob(f'*{ext}'):
                image_files[img_file.name.lower()] = img_file
            for img_file in folder.glob(f'*{ext.upper()}'):
                image_files[img_file.name.lower()] = img_file

        return image_files

    def find_common_files(self):
        """Find common files between folders"""
        common_names = set(self.images1.keys()) & set(self.images2.keys())
        return sorted(list(common_names))

    def load_and_resize_image(self, img_path, target_height=400):
        """Load and resize image maintaining aspect ratio"""
        img = cv2.imread(str(img_path))
        if img is None:
            return None

        h, w = img.shape[:2]
        aspect_ratio = w / h
        new_width = int(target_height * aspect_ratio)

        return cv2.resize(img, (new_width, target_height))

    def create_comparison_image(self):
        """Create vertical comparison image"""
        filename = self.common_files[self.current_index]

        img1_path = self.images1[filename]
        img2_path = self.images2[filename]

        img1 = self.load_and_resize_image(img1_path)
        img2 = self.load_and_resize_image(img2_path)

        if img1 is None or img2 is None:
            return None, filename

        # Resize to same width
        w1, w2 = img1.shape[1], img2.shape[1]
        target_width = min(w1, w2)

        if w1 != target_width:
            h1 = int(img1.shape[0] * target_width / w1)
            img1 = cv2.resize(img1, (target_width, h1))

        if w2 != target_width:
            h2 = int(img2.shape[0] * target_width / w2)
            img2 = cv2.resize(img2, (target_width, h2))

        # Create divider and labels
        divider = np.ones((3, target_width, 3), dtype=np.uint8) * 255

        label_height = 30
        label1 = np.ones((label_height, target_width, 3), dtype=np.uint8) * 70
        label2 = np.ones((label_height, target_width, 3), dtype=np.uint8) * 70

        cv2.putText(label1, f"Top: {self.folder1.name}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(label2, f"Bottom: {self.folder2.name}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        comparison = np.vstack([label1, img1, divider, label2, img2])

        # Add info bar
        info_height = 60
        info_bar = np.ones((info_height, comparison.shape[1], 3), dtype=np.uint8) * 50

        text_info = [
            f"Image {self.current_index + 1}/{len(self.common_files)}: {filename}",
            f"Use arrow keys to navigate"
        ]

        for i, text in enumerate(text_info):
            cv2.putText(info_bar, text, (10, 20 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Add controls bar
        controls_height = 25
        controls_bar = np.ones((controls_height, comparison.shape[1], 3), dtype=np.uint8) * 30
        controls_text = "Controls: ←/→(Nav) | s(Save) | h(Help) | q/ESC(Quit)"
        cv2.putText(controls_bar, controls_text, (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        final_image = np.vstack([info_bar, comparison, controls_bar])

        return final_image, filename

    def save_current_comparison(self, display_img, filename):
        """Save current comparison to disk"""
        self.save_dir.mkdir(exist_ok=True)

        base_name = Path(filename).stem
        save_path = self.save_dir / f"comparison_{base_name}_{self.current_index:03d}.png"

        cv2.imwrite(str(save_path), display_img)
        print(f"Saved: {save_path}")
        return save_path

    def show_help(self):
        """Display help information"""
        print("\n" + "=" * 50)
        print("CONTROLS")
        print("=" * 50)
        print("Navigation:")
        print("  ←/→, n/p, Space : Navigate images")
        print("  Home/End : First/Last image")
        print("\nActions:")
        print("  s : Save comparison")
        print("  i : Show image info")
        print("  h : Show help")
        print("\nExit: q or ESC")
        print("=" * 50)

    def show_image_info(self):
        """Display current image info"""
        filename = self.common_files[self.current_index]
        img1_path = self.images1[filename]
        img2_path = self.images2[filename]

        img1 = cv2.imread(str(img1_path))
        img2 = cv2.imread(str(img2_path))

        print(f"\nIMAGE: {filename}")
        print("-" * 40)
        print(f"Top ({self.folder1.name}): {img1.shape[1]}x{img1.shape[0]}")
        print(f"Bottom ({self.folder2.name}): {img2.shape[1]}x{img2.shape[0]}")

    def run(self):
        """Start interactive session"""
        print("Starting comparison... Press 'h' for help")

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1200, 600)

        while True:
            display_img, filename = self.create_comparison_image()

            if display_img is None:
                print(f"Error loading: {filename}")
                self.current_index = (self.current_index + 1) % len(self.common_files)
                continue

            cv2.imshow(self.window_name, display_img)
            key = cv2.waitKey(0) & 0xFF

            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key in [ord('n'), ord('d'), 32, 83]:  # n, d, Space, Right Arrow
                self.current_index = (self.current_index + 1) % len(self.common_files)
            elif key in [ord('p'), ord('a'), 81]:  # p, a, Left Arrow
                self.current_index = (self.current_index - 1) % len(self.common_files)
            elif key == ord('s'):  # Save
                self.save_current_comparison(display_img, filename)
            elif key == ord('h'):  # Help
                self.show_help()
            elif key == ord('i'):  # Info
                self.show_image_info()
            elif key == 71:  # Home
                self.current_index = 0
            elif key == 79:  # End
                self.current_index = len(self.common_files) - 1

        cv2.destroyAllWindows()
        print("Session ended")


def main():
    parser = argparse.ArgumentParser(description="Interactive Image Comparison Tool")
    parser.add_argument("folder1", help="First folder path")
    parser.add_argument("folder2", help="Second folder path")
    parser.add_argument("--save-dir", default="comparisons", help="Save directory")

    args = parser.parse_args()

    try:
        comparator = InteractiveImageComparator(args.folder1, args.folder2, args.save_dir)
        comparator.run()
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    # Default paths for direct execution
    folder1 = "/home/jamie/labsvision_corpus/data_cleaned/mislabeled_250828/inference_mse/20250912-122225"
    folder2 = "/home/jamie/labsvision_corpus/data_cleaned/mislabeled_250828/inference_dicefocal/20250912-124715"
    save_dir = "image_comparisons_dicefocal"

    if os.path.exists(folder1) and os.path.exists(folder2):
        comparator = InteractiveImageComparator(folder1, folder2, save_dir)
        comparator.run()
    else:
        print("Usage: python interactively_compare_imgs.py folder1 folder2 [--save-dir output]")