'''
CSV Analysis Tool for Multi-Slot Experimental Data

Analyzes CSV files containing time-series measurement data from multiple experimental slots.
Processes files with the naming convention: TIMESTAMP_slot-X_new.csv

Usage:
- Update base_dir and compare_dir paths in main() function
- Run script to generate plots and statistical analysis
- Results are saved to ./plots/TIMESTAMP/ directory

File Structure Expected:
- Input: CSV files with columns '# pts(s)' (time) and 'measure(mm)' (distance)
- Output: Individual run plots, comparison plots, and stitched grid images
'''

import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
from PIL import Image
from datetime import datetime

SLOT_COLORS = {
    'slot-1': 'red',
    'slot-2': 'blue',
    'slot-3': 'green',
    'slot-4': 'orange',
    'slot-5': 'purple',
    'slot-6': 'brown',
    'slot-7': 'pink',
    'slot-8': 'gray',
    'slot-9': 'olive',
    'slot-10': 'cyan',
    'slot-11': 'magenta',
    'slot-12': 'teal'
}


def extract_run_id_and_slot(filename):
    """Extract run ID (timestamp) and slot from filename"""
    # Example: 2025-07-30T20-15-27.031326Z_slot-1_new (no extension)
    basename = os.path.basename(filename)
    parts = basename.split('_')

    # Extract timestamp (run_id) and slot
    run_id = parts[0]  # 2025-07-30T20-15-27.031326Z
    slot = parts[1]  # slot-1

    return run_id, slot


def analyze_run_variability(csv_file_path, time_limit=30, time_start=0):
    try:
        df = pd.read_csv(csv_file_path)

        # Rename columns to match expected format
        df = df.rename(columns={
            '# pts(s)': 'time',
            'measure(mm)': 'distance_raw'
        })

        # Filter by time range
        df_filtered = df[(df['time'] >= time_start) & (df['time'] <= df['time'].min() + time_limit)]

        if len(df_filtered) == 0:
            return None

        run_id, slot = extract_run_id_and_slot(csv_file_path)

        stats = {
            'run_id': run_id,
            'slot': slot,
            'file': csv_file_path,
            'mean': df_filtered['distance_raw'].mean(),
            'std': df_filtered['distance_raw'].std(),
            'range': df_filtered['distance_raw'].max() - df_filtered['distance_raw'].min(),
            'cv': df_filtered['distance_raw'].std() / df_filtered['distance_raw'].mean() * 100,
            'final_position': df_filtered['distance_raw'].iloc[-1],
            'initial_position': df_filtered['distance_raw'].iloc[0],
            'count': len(df_filtered),
            'data': df_filtered
        }
        return stats
    except Exception as e:
        print(f"Error processing {csv_file_path}: {e}")
        return None


def group_by_run(all_stats):
    """Group statistics by run ID (timestamp)"""
    run_groups = {}
    for stat in all_stats:
        if stat is None:
            continue
        run_id = stat['run_id']
        run_groups.setdefault(run_id, []).append(stat)
    return run_groups


def print_run_comparison(run_groups):
    """Print comparison statistics for each run"""
    for run_id, runs in run_groups.items():
        print(f"\n=== RUN: {run_id} ===")
        for stat in sorted(runs, key=lambda x: x['slot']):
            print(
                f"Slot {stat['slot']}: mean={stat['mean']:.4f}, std={stat['std']:.4f}, CV={stat['cv']:.2f}%, final={stat['final_position']:.4f}")


def plot_run_variability(run_groups, save_dir, suffix):
    """Create plots for each run showing all slots"""
    os.makedirs(save_dir, exist_ok=True)

    for run_id, run_stats in run_groups.items():
        plt.figure(figsize=(10, 6))

        for stat in run_stats:
            df = stat['data']
            slot = stat['slot']
            color = SLOT_COLORS.get(slot, 'black')

            # Plot using time from file directly
            plt.plot(df['time'], df['distance_raw'], label=slot, linewidth=2, color=color)

        plt.title(f"Run {run_id} - Slot Comparison")
        plt.xlabel("Time (s)")
        plt.ylabel("Distance (mm)")
        plt.legend()
        plt.xlim(30, 65)
        plt.grid(True)
        plt.tight_layout()

        # Clean run_id for filename (replace invalid characters)
        safe_run_id = run_id.replace(':', '-').replace('.', '_')
        plot_filename = f"{safe_run_id}_{suffix}.png"
        plt.savefig(os.path.join(save_dir, plot_filename))
        plt.close()
        print(f"Saved plot for run {run_id} to {save_dir}")


def stitch_plots_grid(image_dir, output_path, cols=2):
    """Stitch individual plots into a grid"""
    image_files = sorted([os.path.join(image_dir, filename) for filename in os.listdir(image_dir)])
    if not image_files:
        print("No run plots found to stitch.")
        return

    images = [Image.open(f) for f in image_files]
    widths, heights = zip(*(img.size for img in images))
    max_width = max(widths)
    max_height = max(heights)
    rows = (len(images) + cols - 1) // cols

    grid_image = Image.new('RGB', (cols * max_width, rows * max_height), color=(255, 255, 255))

    for idx, img in enumerate(images):
        row = idx // cols
        col = idx % cols
        x = col * max_width
        y = row * max_height
        grid_image.paste(img, (x, y))

    grid_image.save(output_path)
    print(f"Grid-stitched image saved to {output_path}")


def extract_run_id_and_slot_compare(filename):
    """Extract run ID and slot from comparison folder files (without '_new' suffix)"""
    # Example: 2025-07-30T20-15-27.031326Z_slot-1 (no extension)
    basename = os.path.basename(filename)
    parts = basename.split('_')

    run_id = parts[0]  # 2025-07-30T20-15-27.031326Z
    slot = parts[1]  # slot-1

    return run_id, slot


def load_comparison_data(csv_file_path, time_limit=30, time_start=0):
    """Load data from comparison files (similar to analyze_run_variability but simpler)"""
    try:
        df = pd.read_csv(csv_file_path)

        # Rename columns to match expected format
        df = df.rename(columns={
            '# pts(s)': 'time',
            'measure(mm)': 'distance_raw'
        })

        # Filter by time range
        df_filtered = df[(df['time'] >= time_start) & (df['time'] <= df['time'].min() + time_limit)]

        if len(df_filtered) == 0:
            return None

        run_id, slot = extract_run_id_and_slot_compare(csv_file_path)

        return {
            'run_id': run_id,
            'slot': slot,
            'file': csv_file_path,
            'data': df_filtered
        }
    except Exception as e:
        print(f"Error processing comparison file {csv_file_path}: {e}")
        return None


def plot_slot_comparison(base_dir, compare_dir, save_dir, time_limit=30):
    """Compare same slots between two directories"""
    os.makedirs(save_dir, exist_ok=True)
    base_files = get_data_file_list(base_dir)
    compare_files = get_data_file_list(compare_dir)

    # Process base files
    base_data = {}
    for file in base_files:
        data = load_comparison_data(file, time_limit, 0)
        if data:
            key = f"{data['run_id']}_{data['slot']}"
            base_data[key] = data

    # Process comparison files
    compare_data = {}
    for file in compare_files:
        data = load_comparison_data(file, time_limit, 0)
        if data:
            key = f"{data['run_id']}_{data['slot']}"
            compare_data[key] = data

    # Find matching pairs and create comparison plots
    matched_pairs = 0
    for key in base_data.keys():
        if key in compare_data:
            matched_pairs += 1
            base_item = base_data[key]
            compare_item = compare_data[key]

            plt.figure(figsize=(10, 6))

            # Get slot color
            slot = base_item['slot']
            base_color = SLOT_COLORS.get(slot, 'black')

            # Create darker and lighter versions of the color
            import matplotlib.colors as mcolors
            base_rgb = mcolors.to_rgb(base_color)
            # Darker version (multiply by 0.7)
            dark_color = tuple(c * 0.7 for c in base_rgb)
            # Lighter version (interpolate with white)
            light_color = tuple(c * 0.7 + 0.3 for c in base_rgb)

            # Plot base data (with '_new' suffix) with 'o' markers
            base_df = base_item['data']
            plt.scatter(base_df['time'], base_df['distance_raw'],
                        c=[dark_color], marker='o', s=20, alpha=0.7,
                        label=f'{slot}')

            # Plot comparison data (without '_new' suffix) with 'x' markers
            compare_df = compare_item['data']
            plt.scatter(compare_df['time'], compare_df['distance_raw'],
                        c=[light_color], marker='x', s=20, alpha=0.7,
                        label=f'{slot}_new')

            plt.title(f"Slot Comparison: {slot} - Run {base_item['run_id']}")
            plt.xlabel("Time (s)")
            plt.ylabel("Distance (mm)")
            plt.legend()
            plt.xlim(30, 65)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            # Save plot
            safe_run_id = base_item['run_id'].replace(':', '-').replace('.', '_')
            plot_filename = f"slot_comparison_{slot}_{safe_run_id}.png"
            plt.savefig(os.path.join(save_dir, plot_filename), dpi=150)
            plt.close()

            print(f"Saved comparison plot for {slot} - {base_item['run_id']}")

    print(f"Created {matched_pairs} slot comparison plots")
    return matched_pairs

def get_data_file_list(root):
    """Return list of files in root directory"""
    file_pattern = "*_slot-*"
    all_files = glob.glob(os.path.join(root, file_pattern))
    data_files = []
    for _file in all_files:
        basename = os.path.basename(_file)
        if 'meta' not in basename and 'raw' not in basename:
            data_files.append(_file)
    print(f"Found {len(data_files)} files")

    return data_files


def main():
    # Update base directory and file pattern
    base_dir = "/home/jamie/Work/labsvision/output_original_250808"  # Update this path
    compare_dir = "/home/jamie/Work/labsvision/output_ep40_250808"  # Update this path

    start_time = 0
    time_length = 30  # seconds from start of each file

    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp = '2025-08-08T12-56-37.556721Z'
    save_dir = f"./plots/{timestamp}"

    data_files = get_data_file_list(base_dir)
    all_stats = [analyze_run_variability(f, time_length, start_time) for f in sorted(data_files)]
    all_stats = [s for s in all_stats if s is not None]
    run_groups = group_by_run(all_stats)
    print_run_comparison(run_groups)
    plot_run_variability(run_groups, save_dir, suffix='original')


    data_files = get_data_file_list(compare_dir)
    all_stats = [analyze_run_variability(f, time_length, start_time) for f in sorted(data_files)]
    all_stats = [s for s in all_stats if s is not None]
    run_groups = group_by_run(all_stats)
    print_run_comparison(run_groups)
    plot_run_variability(run_groups, save_dir, suffix='new')


    # slot comparison between directories
    print("\n" + "=" * 50)
    print("Creating slot comparison plots...")
    slot_compare_dir = os.path.join(save_dir, 'slots')
    os.makedirs(slot_compare_dir,exist_ok=True)
    matched_pairs = plot_slot_comparison(base_dir, compare_dir, slot_compare_dir, time_length)

    if matched_pairs > 0:
        # Stitch comparison plots
        stiched_plot_path = os.path.join(save_dir, 'stiched.png')
        stitch_plots_grid(slot_compare_dir,
                          stiched_plot_path,
                          cols=2)


if __name__ == '__main__':
    main()