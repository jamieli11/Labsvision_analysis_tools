#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Image Concatenation Tool

Concatenates multiple images horizontally or vertically with optional labels.
Automatically resizes images to maintain consistent dimensions and aspect ratios.

Usage:
  python concate_imgs.py image1.jpg image2.jpg -d horizontal -o result.jpg
  python concate_imgs.py *.png -d vertical -l "Image A" "Image B" "Image C"
  python concate_imgs.py img1.jpg img2.jpg --font-scale 1.5 --bg-color 255 0 0

"""

import cv2
import numpy as np
import argparse
import os
from typing import List, Optional, Tuple


def resize_images_to_same_height(images: List[np.ndarray]) -> List[np.ndarray]:
    """Resize all images to the same height (for horizontal concatenation)"""
    if not images:
        return images

    # Find minimum height
    min_height = min(img.shape[0] for img in images)

    resized_images = []
    for img in images:
        if img.shape[0] != min_height:
            # Calculate new width maintaining aspect ratio
            aspect_ratio = img.shape[1] / img.shape[0]
            new_width = int(min_height * aspect_ratio)
            resized_img = cv2.resize(img, (new_width, min_height))
            resized_images.append(resized_img)
        else:
            resized_images.append(img)

    return resized_images


def resize_images_to_same_width(images: List[np.ndarray]) -> List[np.ndarray]:
    """Resize all images to the same width (for vertical concatenation)"""
    if not images:
        return images

    # Find minimum width
    min_width = min(img.shape[1] for img in images)

    resized_images = []
    for img in images:
        if img.shape[1] != min_width:
            # Calculate new height maintaining aspect ratio
            aspect_ratio = img.shape[0] / img.shape[1]
            new_height = int(min_width * aspect_ratio)
            resized_img = cv2.resize(img, (min_width, new_height))
            resized_images.append(resized_img)
        else:
            resized_images.append(img)

    return resized_images


def add_label_to_image(img: np.ndarray, label: str,
                       font_scale: float = 1.0,
                       thickness: int = 2,
                       bg_color: Tuple[int, int, int] = (0, 0, 0),
                       text_color: Tuple[int, int, int] = (255, 255, 255),
                       padding: int = 5) -> np.ndarray:
    """Add label to the top-left corner of the image"""
    if not label:
        return img

    img_copy = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    # Draw background rectangle
    cv2.rectangle(img_copy,
                  (0, 0),
                  (text_width + 2 * padding, text_height + 2 * padding + baseline),
                  bg_color, -1)

    # Draw text
    cv2.putText(img_copy, label,
                (padding, text_height + padding),
                font, font_scale, text_color, thickness, cv2.LINE_AA)

    return img_copy


def concatenate_images(image_paths: List[str],
                       direction: str = 'horizontal',
                       labels: Optional[List[str]] = None,
                       output_path: str = 'concatenated_image.jpg',
                       font_scale: float = 1.0,
                       bg_color: Tuple[int, int, int] = (0, 0, 0),
                       text_color: Tuple[int, int, int] = (255, 255, 255)) -> bool:
    """
    Concatenate multiple images

    Args:
        image_paths: List of image file paths
        direction: Concatenation direction, 'horizontal' or 'vertical'
        labels: Optional list of labels for images
        output_path: Output file path
        font_scale: Font size for labels
        bg_color: Label background color (B, G, R)
        text_color: Text color (B, G, R)

    Returns:
        bool: Whether the operation was successful
    """

    if not image_paths:
        print("Error: No image paths provided")
        return False

    # Check if files exist
    for path in image_paths:
        if not os.path.exists(path):
            print(f"Error: File not found - {path}")
            return False

    try:
        # Load all images
        images = []
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                print(f"Error: Cannot read image - {path}")
                return False
            images.append(img)

        print(f"Successfully loaded {len(images)} images")

        # Add labels
        if labels:
            if len(labels) != len(images):
                print(f"Warning: Number of labels ({len(labels)}) doesn't match number of images ({len(images)})")
                # Pad or truncate labels
                while len(labels) < len(images):
                    labels.append("")
                labels = labels[:len(images)]

            for i, label in enumerate(labels):
                if label:
                    images[i] = add_label_to_image(images[i], label, font_scale,
                                                   bg_color=bg_color, text_color=text_color)

        # Resize images based on direction
        if direction.lower() == 'horizontal':
            images = resize_images_to_same_height(images)
            result = np.hstack(images)
            print("Horizontal concatenation completed")
        elif direction.lower() == 'vertical':
            images = resize_images_to_same_width(images)
            result = np.vstack(images)
            print("Vertical concatenation completed")
        else:
            print("Error: Direction must be 'horizontal' or 'vertical'")
            return False

        # Save result
        success = cv2.imwrite(output_path, result)
        if success:
            print(f"Concatenated image saved to: {output_path}")
            print(f"Output image dimensions: {result.shape[1]} x {result.shape[0]}")
            return True
        else:
            print(f"Error: Failed to save image - {output_path}")
            return False

    except Exception as e:
        print(f"Error occurred during processing: {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Concatenate multiple images with optional labels')
    parser.add_argument('images', nargs='+', help='Input image paths')
    parser.add_argument('-d', '--direction', choices=['horizontal', 'vertical'],
                        default='horizontal', help='Concatenation direction (default: horizontal)')
    parser.add_argument('-o', '--output', default='concatenated_image.jpg',
                        help='Output file path (default: concatenated_image.jpg)')
    parser.add_argument('-l', '--labels', nargs='*',
                        help='Image labels, provided in order of images')
    parser.add_argument('--font-scale', type=float, default=1.0,
                        help='Font size (default: 1.0)')
    parser.add_argument('--bg-color', nargs=3, type=int, default=[0, 0, 0],
                        help='Label background color B G R (default: 0 0 0)')
    parser.add_argument('--text-color', nargs=3, type=int, default=[255, 255, 255],
                        help='Text color B G R (default: 255 255 255)')

    args = parser.parse_args()

    # Convert color format
    bg_color = tuple(args.bg_color)
    text_color = tuple(args.text_color)

    print("=" * 50)
    print("Image Concatenation Tool")
    print("=" * 50)
    print(f"Input images: {len(args.images)} files")
    print(f"Direction: {args.direction}")
    print(f"Output path: {args.output}")
    if args.labels:
        print(f"Labels: {args.labels}")
    print("=" * 50)

    success = concatenate_images(
        image_paths=args.images,
        direction=args.direction,
        labels=args.labels,
        output_path=args.output,
        font_scale=args.font_scale,
        bg_color=bg_color,
        text_color=text_color
    )

    if success:
        print("✓ Operation completed successfully!")
    else:
        print("✗ Operation failed!")


if __name__ == "__main__":
    # Run command line mode when script is executed directly
    main()

    # Example usage (uncomment to run directly)
    """
    # Example usage
    image_files = ["image1.jpg", "image2.jpg", "image3.jpg"]
    labels = ["Image A", "Image B", "Image C"]

    # Horizontal concatenation
    concatenate_images(image_files, 'horizontal', labels, 'horizontal_result.jpg')

    # Vertical concatenation
    concatenate_images(image_files, 'vertical', labels, 'vertical_result.jpg')
    """