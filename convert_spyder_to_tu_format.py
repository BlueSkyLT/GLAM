#!/usr/bin/env python3
"""
Convert Spyder time-series data to TUDataset format for use with GLAM algorithm.

This script converts the spyder dataset from CSV format to the TUDataset format
expected by PyTorch Geometric and the GLAM algorithm.

Author: GitHub Copilot Assistant
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import warnings
warnings.filterwarnings('ignore')


def load_day_data(day_folder, day_num):
    """
    Load all 4 event types for a specific day and combine into node features.
    
    Args:
        day_folder: Path to PRE or POST folder
        day_num: Day number (e.g., 0 for run_000)
        
    Returns:
        dict: {node_id: [features]} where features is 160-dim (40 bins × 4 events)
    """
    node_features = {}
    
    for event_type in range(1, 5):  # events 1-4
        csv_file = day_folder / f"run_{day_num:03d}_event_{event_type}.csv"
        
        if not csv_file.exists():
            print(f"Warning: {csv_file} does not exist, skipping...")
            continue
            
        try:
            df = pd.read_csv(csv_file)
            
            for _, row in df.iterrows():
                node_id = row['node']
                # Extract the 40 bin values (excluding the 'node' column)
                bins = row.iloc[1:41].values.astype(float)
                
                if node_id not in node_features:
                    node_features[node_id] = []
                    
                node_features[node_id].extend(bins)
                
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")
            continue
    
    # Ensure all nodes have exactly 160 features (40 bins × 4 events)
    complete_features = {}
    for node_id, features in node_features.items():
        if len(features) == 160:  # 40 bins × 4 events
            complete_features[node_id] = features
        else:
            print(f"Warning: Node {node_id} in day {day_num} has {len(features)} features, expected 160")
            # Pad with zeros if missing features
            while len(features) < 160:
                features.append(0.0)
            complete_features[node_id] = features[:160]
    
    return complete_features


def create_graph_structure(node_features, method='knn', k=5, threshold=0.1):
    """
    Create graph structure (edges) from node features.
    
    Args:
        node_features: dict of {node_id: features}
        method: 'knn', 'threshold', or 'complete'
        k: number of neighbors for knn method
        threshold: similarity threshold for threshold method
        
    Returns:
        list: List of edges as (node1, node2) tuples
    """
    if len(node_features) == 0:
        return []
    
    node_ids = list(node_features.keys())
    features_matrix = np.array([node_features[nid] for nid in node_ids])
    
    edges = []
    
    if method == 'complete':
        # Fully connected graph
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                edges.append((node_ids[i], node_ids[j]))
                
    elif method == 'knn':
        # k-nearest neighbors
        if len(node_ids) > 1:
            k = min(k, len(node_ids) - 1)
            nbrs = NearestNeighbors(n_neighbors=k + 1, metric='cosine').fit(features_matrix)
            _, indices = nbrs.kneighbors(features_matrix)
            
            for i, neighbors in enumerate(indices):
                for neighbor_idx in neighbors[1:]:  # Skip self (first neighbor)
                    if i != neighbor_idx:
                        edges.append((node_ids[i], node_ids[neighbor_idx]))
                        
    elif method == 'threshold':
        # Threshold-based similarity
        similarity_matrix = cosine_similarity(features_matrix)
        
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                if similarity_matrix[i, j] > threshold:
                    edges.append((node_ids[i], node_ids[j]))
    
    return edges


def convert_spyder_to_tu_format(spyder_data_path, output_path, graph_method='knn', k=5, threshold=0.1):
    """
    Convert spyder dataset to TUDataset format.
    
    Args:
        spyder_data_path: Path to spyder dataset
        output_path: Output path for TUDataset format files
        graph_method: Method for creating graph structure
        k: Number of neighbors for KNN
        threshold: Similarity threshold
    """
    spyder_path = Path(spyder_data_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Paths to PRE and POST folders
    pre_folder = spyder_path / "PRE"
    post_folder = spyder_path / "POST"
    
    if not pre_folder.exists() or not post_folder.exists():
        raise ValueError(f"PRE or POST folders not found in {spyder_path}")
    
    print("Loading spyder dataset...")
    
    # Collect all graphs and their data
    all_edges = []
    all_node_features = []
    all_graph_indicators = []
    all_graph_labels = []
    
    global_node_counter = 1  # TUDataset format uses 1-based indexing
    graph_counter = 1
    
    # Process PRE (normal) data
    print("Processing PRE (normal) data...")
    pre_files = [f for f in pre_folder.glob("run_*_event_1.csv")]
    day_numbers = sorted([int(f.stem.split('_')[1]) for f in pre_files])
    
    for day_num in day_numbers:
        print(f"Processing PRE day {day_num}...")
        node_features = load_day_data(pre_folder, day_num)
        
        if len(node_features) == 0:
            print(f"No valid data for PRE day {day_num}, skipping...")
            continue
        
        # Create local to global node mapping for this graph
        local_to_global = {}
        for local_node_id in sorted(node_features.keys()):
            local_to_global[local_node_id] = global_node_counter
            global_node_counter += 1
        
        # Add node features
        for local_node_id in sorted(node_features.keys()):
            all_node_features.append(node_features[local_node_id])
            all_graph_indicators.append(graph_counter)
        
        # Create edges for this graph
        edges = create_graph_structure(node_features, graph_method, k, threshold)
        for edge in edges:
            global_edge = (local_to_global[edge[0]], local_to_global[edge[1]])
            all_edges.append(global_edge)
            # Add reverse edge for undirected graph
            all_edges.append((global_edge[1], global_edge[0]))
        
        # Graph label (0 for normal)
        all_graph_labels.append(0)
        graph_counter += 1
    
    # Process POST (anomalous) data
    print("Processing POST (anomalous) data...")
    post_files = [f for f in post_folder.glob("run_*_event_1.csv")]
    day_numbers = sorted([int(f.stem.split('_')[1]) for f in post_files])
    
    for day_num in day_numbers:
        print(f"Processing POST day {day_num}...")
        node_features = load_day_data(post_folder, day_num)
        
        if len(node_features) == 0:
            print(f"No valid data for POST day {day_num}, skipping...")
            continue
        
        # Create local to global node mapping for this graph
        local_to_global = {}
        for local_node_id in sorted(node_features.keys()):
            local_to_global[local_node_id] = global_node_counter
            global_node_counter += 1
        
        # Add node features
        for local_node_id in sorted(node_features.keys()):
            all_node_features.append(node_features[local_node_id])
            all_graph_indicators.append(graph_counter)
        
        # Create edges for this graph
        edges = create_graph_structure(node_features, graph_method, k, threshold)
        for edge in edges:
            global_edge = (local_to_global[edge[0]], local_to_global[edge[1]])
            all_edges.append(global_edge)
            # Add reverse edge for undirected graph
            all_edges.append((global_edge[1], global_edge[0]))
        
        # Graph label (1 for anomalous)
        all_graph_labels.append(1)
        graph_counter += 1
    
    print(f"Total graphs: {len(all_graph_labels)}")
    print(f"Total nodes: {len(all_node_features)}")
    print(f"Total edges: {len(all_edges)}")
    print(f"Normal graphs: {sum(1 for label in all_graph_labels if label == 0)}")
    print(f"Anomalous graphs: {sum(1 for label in all_graph_labels if label == 1)}")
    
    # Write TUDataset format files
    print("Writing TUDataset format files...")
    
    # Write adjacency list (edges)
    with open(output_path / "SPYDER_A.txt", 'w') as f:
        for edge in all_edges:
            f.write(f"{edge[0]}, {edge[1]}\n")
    
    # Write graph indicators
    with open(output_path / "SPYDER_graph_indicator.txt", 'w') as f:
        for indicator in all_graph_indicators:
            f.write(f"{indicator}\n")
    
    # Write graph labels
    with open(output_path / "SPYDER_graph_labels.txt", 'w') as f:
        for label in all_graph_labels:
            f.write(f"{label}\n")
    
    # Write node attributes
    with open(output_path / "SPYDER_node_attributes.txt", 'w') as f:
        for features in all_node_features:
            f.write(", ".join(f"{feat:.6f}" for feat in features) + "\n")
    
    # Write README
    with open(output_path / "README.txt", 'w') as f:
        f.write(f"""SPYDER Dataset - Converted to TUDataset Format

Dataset Information:
- Total graphs: {len(all_graph_labels)}
- Total nodes: {len(all_node_features)}
- Total edges: {len(all_edges)}
- Normal graphs (label 0): {sum(1 for label in all_graph_labels if label == 0)}
- Anomalous graphs (label 1): {sum(1 for label in all_graph_labels if label == 1)}
- Node features: 160 (40 time bins × 4 event types)
- Graph construction method: {graph_method}

Files:
- SPYDER_A.txt: Edge list (adjacency matrix)
- SPYDER_graph_indicator.txt: Graph membership for each node
- SPYDER_graph_labels.txt: Binary labels for each graph (0=normal, 1=anomalous)
- SPYDER_node_attributes.txt: Node features (160 dimensions per node)

Each graph represents one day of communication data, with nodes representing entities
and node features representing message-sending patterns across 40 time bins for 4 event types.
""")
    
    print(f"Conversion complete! Files saved to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert Spyder dataset to TUDataset format")
    parser.add_argument("--input", "-i", 
                       default="data/spyder_data/dataset_210_runs/rvek",
                       help="Path to spyder dataset folder containing PRE and POST subfolders")
    parser.add_argument("--output", "-o", 
                       default="downloads/SPYDER/raw",
                       help="Output path for TUDataset format files")
    parser.add_argument("--graph_method", "-m", 
                       choices=['knn', 'threshold', 'complete'], 
                       default='knn',
                       help="Method for creating graph structure")
    parser.add_argument("--k", type=int, default=5,
                       help="Number of neighbors for KNN method")
    parser.add_argument("--threshold", type=float, default=0.1,
                       help="Similarity threshold for threshold method")
    
    args = parser.parse_args()
    
    convert_spyder_to_tu_format(
        spyder_data_path=args.input,
        output_path=args.output,
        graph_method=args.graph_method,
        k=args.k,
        threshold=args.threshold
    )


if __name__ == "__main__":
    main()