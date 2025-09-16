#!/usr/bin/env python3
"""
Compare and plot measurement data from JSON files or CSV files
Usage:
  python compare_measurements.py file1.json file2.json
  python compare_measurements.py file1.csv file2.csv
  python compare_measurements.py file1.json file2.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os
import sys
import json

# Define colors for consistent plotting
color1 = '#1f77b4'  # Blue
color2 = '#ff7f0e'  # Orange

def extract_edge_statistics(edges_data):
    """
    Extract min, max, mean X coordinates from edges data

    Args:
        edges_data: Dictionary containing edge information

    Returns:
        Dictionary with edge statistics or None if no edge data
    """
    if not edges_data or 'edges' not in edges_data:
        return None

    edges = edges_data['edges']
    edge_stats = {}

    # Expected edge names
    edge_names = ["left_leading", "left_lagging", "right_leading", "right_lagging"]

    for edge_name in edge_names:
        if edge_name in edges:
            points_2d = edges[edge_name].get('points_2d', [])
            if points_2d:
                x_coords = [point[0] for point in points_2d]
                edge_stats[f"{edge_name}_x_min"] = min(x_coords)
                edge_stats[f"{edge_name}_x_max"] = max(x_coords)
                edge_stats[f"{edge_name}_x_mean"] = sum(x_coords) / len(x_coords)
            else:
                edge_stats[f"{edge_name}_x_min"] = None
                edge_stats[f"{edge_name}_x_max"] = None
                edge_stats[f"{edge_name}_x_mean"] = None
        else:
            edge_stats[f"{edge_name}_x_min"] = None
            edge_stats[f"{edge_name}_x_max"] = None
            edge_stats[f"{edge_name}_x_mean"] = None

    return edge_stats


def load_json_data(json_file_path):
    """
    Extract measurement data from JSON file and convert to DataFrame

    Args:
        json_file_path: Path to input JSON file

    Returns:
        pandas.DataFrame or None if error
    """
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)

        extracted_data = []

        for reading in data.get('readings', []):
            ts_epoch = reading.get('ts_epoch')
            data_section = reading.get('data', {})
            raw_distance = data_section.get('raw')
            details = data_section.get('details', {})

            # Extract bounding box data
            left_bb = details.get('left', {}).get('bb', [None, None, None, None])
            right_bb = details.get('right', {}).get('bb', [None, None, None, None])

            # Extract edge statistics
            edge_stats = extract_edge_statistics(details)

            # Create row data
            row_data = {
                'ts_epoch': ts_epoch,
                'raw_distance_mm': raw_distance,
                'left_x': left_bb[0] if len(left_bb) > 0 else None,
                'left_y': left_bb[1] if len(left_bb) > 1 else None,
                'left_w': left_bb[2] if len(left_bb) > 2 else None,
                'left_h': left_bb[3] if len(left_bb) > 3 else None,
                'right_x': right_bb[0] if len(right_bb) > 0 else None,
                'right_y': right_bb[1] if len(right_bb) > 1 else None,
                'right_w': right_bb[2] if len(right_bb) > 2 else None,
                'right_h': right_bb[3] if len(right_bb) > 3 else None,
            }

            # Add edge statistics if available
            if edge_stats:
                row_data.update(edge_stats)

            extracted_data.append(row_data)

        if not extracted_data:
            print(f"Warning: No readings found in {json_file_path}")
            return None

        return pd.DataFrame(extracted_data)

    except FileNotFoundError:
        print(f"Error: File '{json_file_path}' not found")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format in '{json_file_path}': {e}")
        return None
    except Exception as e:
        print(f"Error processing JSON file '{json_file_path}': {e}")
        return None


def load_csv_data(csv_file_path):
    """
    Load CSV data and validate required columns

    Args:
        csv_file_path: Path to CSV file

    Returns:
        pandas.DataFrame or None if error
    """
    try:
        df = pd.read_csv(csv_file_path)

        # Check required columns for basic functionality
        basic_required_cols = ['ts_epoch', 'raw_distance_mm', 'left_x', 'left_w', 'right_x', 'right_w']
        missing_basic_cols = [col for col in basic_required_cols if col not in df.columns]

        if missing_basic_cols:
            print(f"Error: Missing basic columns in {csv_file_path}: {missing_basic_cols}")
            return None

        return df

    except FileNotFoundError:
        print(f"Error: File not found: {csv_file_path}")
        return None
    except Exception as e:
        print(f"Error loading CSV {csv_file_path}: {e}")
        return None


def load_data_file(file_path):
    """
    Load data from either JSON or CSV file based on file extension

    Args:
        file_path: Path to data file (.json or .csv)

    Returns:
        pandas.DataFrame or None if error
    """
    if not os.path.exists(file_path):
        print(f"Error: File does not exist: {file_path}")
        return None

    file_ext = os.path.splitext(file_path)[1].lower()

    if file_ext == '.json':
        print(f"Loading JSON file: {file_path}")
        return load_json_data(file_path)
    elif file_ext == '.csv':
        print(f"Loading CSV file: {file_path}")
        return load_csv_data(file_path)
    else:
        print(f"Error: Unsupported file format '{file_ext}'. Use .json or .csv files")
        return None


def preprocess_dataframe(df):
    """
    Preprocess DataFrame: add relative time and derived columns

    Args:
        df: Input DataFrame

    Returns:
        Preprocessed DataFrame
    """
    # Convert time to relative time (starting from 0)
    df = df.copy()
    df['time_relative'] = df['ts_epoch'] - df['ts_epoch'].min()

    # Calculate derived columns
    df['left_right_edge'] = df['left_x'] + df['left_w']
    df['right_right_edge'] = df['right_x'] + df['right_w']

    return df


def plot_edge_comparison(df1, df2, file1_name, file2_name, output_dir="plots"):
    """
    Create comparison plots for edge statistics data

    Args:
        df1, df2: pandas DataFrames with edge statistics data
        file1_name, file2_name: Names for legend
        output_dir: Directory to save plots
    """

    # Check if edge data is available
    edge_names = ["left_leading", "left_lagging", "right_leading", "right_lagging"]
    has_edge_data1 = any(f"{edge}_x_mean" in df1.columns for edge in edge_names)
    has_edge_data2 = any(f"{edge}_x_mean" in df2.columns for edge in edge_names)

    if not has_edge_data1 or not has_edge_data2:
        print("Warning: Edge data not found in one or both files. Skipping edge plots.")
        return

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Create edge comparison plots
    for edge_name in edge_names:
        plt.figure(figsize=(10, 6))

        # Check if data exists for this edge
        mean_col = f"{edge_name}_x_mean"

        if mean_col not in df1.columns or mean_col not in df2.columns:
            print(f"Warning: Mean data for {edge_name} not found. Skipping.")
            plt.close()
            continue

        # Plot only mean for each dataset - hollow markers
        plt.scatter(df1['time_relative'], df1[mean_col],
                    s=25, marker='o', facecolors='none', edgecolors=color1,
                    label=file1_name, alpha=0.8)
        plt.scatter(df2['time_relative'], df2[mean_col],
                    s=25, marker='^', facecolors='none', edgecolors=color2,
                    label=file2_name, alpha=0.8)

        # Formatting
        edge_title = edge_name.replace('_', ' ').title()
        plt.title(f'{edge_title} Edge Mean X vs Time', fontsize=14)
        plt.xlabel('Time (seconds)', fontsize=12)
        plt.ylabel('X Coordinate (pixels)', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)

        # Save plot
        output_path = os.path.join(output_dir, f'{edge_name}_x_coords_vs_time.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved: {output_path}")


def plot_comparison(df1, df2, file1_name, file2_name, output_dir="plots"):
    """
    Create comparison plots for measurement data

    Args:
        df1, df2: pandas DataFrames with measurement data
        file1_name, file2_name: Names for legend
        output_dir: Directory to save plots
    """

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Plot configurations for basic measurements
    plots_config = [
        {
            'y_col': 'raw_distance_mm',
            'title': 'Raw Distance vs Time',
            'ylabel': 'Distance (mm)',
            'filename': 'distance_vs_time.png'
        },
        {
            'y_col': 'left_x',
            'title': 'Left Marker X Position vs Time',
            'ylabel': 'Left X (pixels)',
            'filename': 'left_x_vs_time.png'
        },
        {
            'y_col': 'left_right_edge',
            'title': 'Left Marker Right Edge vs Time',
            'ylabel': 'Left Right Edge (pixels)',
            'filename': 'left_right_edge_vs_time.png'
        },
        {
            'y_col': 'right_x',
            'title': 'Right Marker X Position vs Time',
            'ylabel': 'Right X (pixels)',
            'filename': 'right_x_vs_time.png'
        },
        {
            'y_col': 'right_right_edge',
            'title': 'Right Marker Right Edge vs Time',
            'ylabel': 'Right Right Edge (pixels)',
            'filename': 'right_right_edge_vs_time.png'
        }
    ]

    # Create basic plots
    for plot_config in plots_config:
        if plot_config['y_col'] in df1.columns and plot_config['y_col'] in df2.columns:
            plt.figure(figsize=(10, 6))

            # Plot data from both files - hollow markers
            plt.scatter(df1['time_relative'], df1[plot_config['y_col']],
                     s=25, marker='o', facecolors='none', edgecolors=color1,
                     label=file1_name, alpha=0.8)
            plt.scatter(df2['time_relative'], df2[plot_config['y_col']],
                     s=25, marker='^', facecolors='none', edgecolors=color2,
                     label=file2_name, alpha=0.8)

            # Formatting
            plt.title(plot_config['title'], fontsize=14)
            plt.xlabel('Time (seconds)', fontsize=12)
            plt.ylabel(plot_config['ylabel'], fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)

            # Save plot
            output_path = os.path.join(output_dir, plot_config['filename'])
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()

            print(f"Saved: {output_path}")

    # Create edge comparison plots
    plot_edge_comparison(df1, df2, file1_name, file2_name, output_dir)


def print_data_summary(df1, df2, file1_name, file2_name):
    """
    Print summary statistics for both datasets
    """
    print(f"\n=== Data Summary ===")
    print(f"{file1_name}:")
    print(f"  Records: {len(df1)}")
    print(f"  Time range: {df1['time_relative'].min():.3f} - {df1['time_relative'].max():.3f} seconds")
    print(f"  Distance range: {df1['raw_distance_mm'].min():.3f} - {df1['raw_distance_mm'].max():.3f} mm")

    print(f"\n{file2_name}:")
    print(f"  Records: {len(df2)}")
    print(f"  Time range: {df2['time_relative'].min():.3f} - {df2['time_relative'].max():.3f} seconds")
    print(f"  Distance range: {df2['raw_distance_mm'].min():.3f} - {df2['raw_distance_mm'].max():.3f} mm")


def main():
    parser = argparse.ArgumentParser(description='Compare measurement data from JSON or CSV files')
    parser.add_argument('file1', help='First data file (.json or .csv)')
    parser.add_argument('file2', help='Second data file (.json or .csv)')
    parser.add_argument('--output_dir', default='plots',
                        help='Directory to save plots (default: plots)')
    parser.add_argument('--names', nargs=2, metavar=('NAME1', 'NAME2'),
                        help='Custom names for the two datasets (default: filenames)')

    args = parser.parse_args()

    # Load data from both files
    df1 = load_data_file(args.file1)
    if df1 is None:
        sys.exit(1)

    df2 = load_data_file(args.file2)
    if df2 is None:
        sys.exit(1)

    # Preprocess data
    df1 = preprocess_dataframe(df1)
    df2 = preprocess_dataframe(df2)

    # Determine names for legend
    if args.names:
        file1_name, file2_name = args.names
    else:
        file1_name = os.path.splitext(os.path.basename(args.file1))[0]
        file2_name = os.path.splitext(os.path.basename(args.file2))[0]

    # Print summary
    print_data_summary(df1, df2, file1_name, file2_name)

    # Create plots
    print(f"\nGenerating comparison plots...")
    plot_comparison(df1, df2, file1_name, file2_name, args.output_dir)

    print(f"\nAll outputs saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()