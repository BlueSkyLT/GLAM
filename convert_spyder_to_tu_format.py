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
    Supports both old format (4 separate CSV files) and new format (single consolidated CSV).
    
    Args:
        day_folder: Path to PRE or POST folder
        day_num: Day number (e.g., 0 for run_000)
        
    Returns:
        dict: {node_id: [features]} where features is 40-dim (new format) or 160-dim (old format)
    """
    node_features = {}
    
    # Check for new consolidated format first
    consolidated_file = day_folder / f"run_{day_num:03d}_all_events.csv"
    
    if consolidated_file.exists():
        # New format: single CSV with all events
        try:
            df = pd.read_csv(consolidated_file)
            
            for _, row in df.iterrows():
                node_id = row['node']
                # Extract all bin values (excluding the 'node' column)
                bins = row.iloc[1:].values.astype(float)
                node_features[node_id] = bins.tolist()
                
        except Exception as e:
            print(f"Error reading {consolidated_file}: {e}")
            return {}
            
    else:
        # Old format: 4 separate CSV files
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
        
        # Ensure all nodes have exactly 160 features (40 bins × 4 events) for old format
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
    
    return node_features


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


def load_bipartite_matrix(bipartite_file):
    """
    Load bipartite matrix for person-community mapping.
    
    Args:
        bipartite_file: Path to bipartite matrix CSV file
        
    Returns:
        dict: {person_id: [community_ids]} mapping persons to communities
    """
    if not Path(bipartite_file).exists():
        print(f"Warning: Bipartite matrix file {bipartite_file} not found")
        return {}
    
    try:
        df = pd.read_csv(bipartite_file)
        
        # Assuming first column is communities (h0, h1, ...) and rest are persons (p0, p1, ...)
        person_to_communities = {}
        community_names = df.iloc[:, 0].values  # First column
        person_names = df.columns[1:]  # Skip first column
        
        for i, person in enumerate(person_names):
            person_id = int(person[1:]) if person.startswith('p') else i  # Extract number from 'p0', 'p1', etc.
            communities = []
            
            for j, community in enumerate(community_names):
                if df.iloc[j, i + 1] == 1:  # +1 to skip first column
                    community_id = int(community[1:]) if community.startswith('h') else j  # Extract number from 'h0', 'h1', etc.
                    communities.append(community_id)
            
            if communities:
                person_to_communities[person_id] = communities
        
        return person_to_communities
        
    except Exception as e:
        print(f"Error reading bipartite matrix from {bipartite_file}: {e}")
        return {}


def create_bipartite_graph(node_features, person_to_communities, star_expanded=False):
    """
    Create bipartite graph structure from person-community mapping.
    
    Args:
        node_features: dict of {node_id: features}
        person_to_communities: dict of {person_id: [community_ids]}
        star_expanded: bool, if True create star-expanded hypergraph
        
    Returns:
        list: List of edges as (node1, node2) tuples
        dict: Additional info for star-expanded graphs
    """
    edges = []
    star_info = {}
    
    if star_expanded:
        # Create star-expanded bipartite graph
        # Persons are regular nodes, communities become hypernodes
        max_person_id = max(node_features.keys()) if node_features else 0
        
        # Create mapping for community hypernodes
        communities_in_use = set()
        for communities in person_to_communities.values():
            communities_in_use.update(communities)
        
        community_to_hypernode = {}
        hypernode_counter = max_person_id + 1
        
        for community_id in sorted(communities_in_use):
            community_to_hypernode[community_id] = hypernode_counter
            hypernode_counter += 1
        
        # Create edges between persons and community hypernodes
        for person_id, communities in person_to_communities.items():
            if person_id in node_features:  # Only connect persons that exist in this day
                for community_id in communities:
                    hypernode_id = community_to_hypernode[community_id]
                    edges.append((person_id, hypernode_id))
        
        star_info = {
            'community_to_hypernode': community_to_hypernode,
            'hypernode_to_community': {v: k for k, v in community_to_hypernode.items()},
            'hypernodes': list(community_to_hypernode.values())
        }
        
    else:
        # Original bipartite: connect persons who share communities
        person_ids = [pid for pid in node_features.keys() if pid in person_to_communities]
        
        for i, person1 in enumerate(person_ids):
            for j in range(i + 1, len(person_ids)):
                person2 = person_ids[j]
                
                # Check if persons share any communities
                communities1 = set(person_to_communities[person1])
                communities2 = set(person_to_communities[person2])
                
                if communities1 & communities2:  # If they share at least one community
                    edges.append((person1, person2))
    
    return edges, star_info


def convert_spyder_to_tu_format(spyder_data_path, output_path, graph_method='knn', k=5, threshold=0.1, 
                               use_new_format=True, bipartite_matrix_file=None, star_expanded=False):
    """
    Convert spyder dataset to TUDataset format.
    
    Args:
        spyder_data_path: Path to spyder dataset
        output_path: Output path for TUDataset format files
        graph_method: Method for creating graph structure ('knn', 'threshold', 'complete', 'original')
        k: Number of neighbors for KNN
        threshold: Similarity threshold
        use_new_format: If True, use new dataset_0916 format; if False, use old format
        bipartite_matrix_file: Path to bipartite matrix CSV file (for 'original' method)
        star_expanded: If True, create star-expanded hypergraph representation
    """
    spyder_path = Path(spyder_data_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load bipartite matrix if using 'original' graph method
    person_to_communities = {}
    if graph_method == 'original':
        if bipartite_matrix_file is None:
            # Default location
            bipartite_matrix_file = spyder_path / "bipartite_matrix_pre.csv"
        person_to_communities = load_bipartite_matrix(bipartite_matrix_file)
        if not person_to_communities:
            print("Warning: Could not load bipartite matrix, falling back to KNN method")
            graph_method = 'knn'
    
    if use_new_format:
        # New format: dataset_0916 structure
        # Paths to train and test folders
        train_folder = spyder_path / "train"
        test_pre_folder = spyder_path / "test" / "PRE"
        test_post_folder = spyder_path / "test" / "POST"
        
        if not train_folder.exists():
            raise ValueError(f"Train folder not found in {spyder_path}")
        if not test_pre_folder.exists() or not test_post_folder.exists():
            raise ValueError(f"Test PRE or POST folders not found in {spyder_path}")
            
        # Collect data from train folder (normal, label 0)
        train_data = []
        if train_folder.exists():
            train_files = [f for f in train_folder.glob("run_*_all_events.csv")]
            for train_file in train_files:
                day_num = int(train_file.stem.split('_')[1])
                train_data.append((train_folder, day_num, 0))  # label 0 for normal
        
        # Collect data from test/PRE folder (normal, label 0)
        test_pre_data = []
        if test_pre_folder.exists():
            pre_files = [f for f in test_pre_folder.glob("run_*_all_events.csv")]
            for pre_file in pre_files:
                day_num = int(pre_file.stem.split('_')[1])
                test_pre_data.append((test_pre_folder, day_num, 0))  # label 0 for normal
        
        # Collect data from test/POST folder (anomalous, label 1)
        test_post_data = []
        if test_post_folder.exists():
            post_files = [f for f in test_post_folder.glob("run_*_all_events.csv")]
            for post_file in post_files:
                day_num = int(post_file.stem.split('_')[1])
                test_post_data.append((test_post_folder, day_num, 1))  # label 1 for anomalous
        
        all_data = train_data + test_pre_data + test_post_data
        
    else:
        # Old format: PRE and POST folders
        pre_folder = spyder_path / "PRE"
        post_folder = spyder_path / "POST"
        
        if not pre_folder.exists() or not post_folder.exists():
            raise ValueError(f"PRE or POST folders not found in {spyder_path}")
        
        # Collect PRE data (normal, label 0)
        pre_data = []
        pre_files = [f for f in pre_folder.glob("run_*_event_1.csv")]
        for pre_file in pre_files:
            day_num = int(pre_file.stem.split('_')[1])
            pre_data.append((pre_folder, day_num, 0))
        
        # Collect POST data (anomalous, label 1)
        post_data = []
        post_files = [f for f in post_folder.glob("run_*_event_1.csv")]
        for post_file in post_files:
            day_num = int(post_file.stem.split('_')[1])
            post_data.append((post_folder, day_num, 1))
        
        all_data = pre_data + post_data
    
    
    print("Loading spyder dataset...")
    
    # Collect all graphs and their data
    all_edges = []
    all_node_features = []
    all_graph_indicators = []
    all_graph_labels = []
    all_star_info = []
    
    global_node_counter = 1  # TUDataset format uses 1-based indexing
    graph_counter = 1
    
    # Process all data
    print(f"Processing {len(all_data)} runs...")
    
    for folder, day_num, label in all_data:
        folder_name = folder.name if hasattr(folder, 'name') else str(folder).split('/')[-1]
        print(f"Processing {folder_name} day {day_num} (label: {label})...")
        
        node_features = load_day_data(folder, day_num)
        
        if len(node_features) == 0:
            print(f"No valid data for {folder_name} day {day_num}, skipping...")
            continue
        
        # Create local to global node mapping for this graph
        local_to_global = {}
        star_info = {}
        
        # For star-expanded graphs, we need to handle hypernodes
        if graph_method == 'original' and star_expanded:
            # Create star-expanded bipartite graph
            edges, star_info = create_bipartite_graph(node_features, person_to_communities, star_expanded=True)
            
            # Add regular nodes
            for local_node_id in sorted(node_features.keys()):
                local_to_global[local_node_id] = global_node_counter
                global_node_counter += 1
            
            # Add hypernodes (communities) - these have no features
            for hypernode_id in star_info.get('hypernodes', []):
                local_to_global[hypernode_id] = global_node_counter
                global_node_counter += 1
                # Add zero features for hypernodes
                feature_dim = len(next(iter(node_features.values())))
                all_node_features.append([0.0] * feature_dim)
                all_graph_indicators.append(graph_counter)
                
        else:
            # Regular processing
            for local_node_id in sorted(node_features.keys()):
                local_to_global[local_node_id] = global_node_counter
                global_node_counter += 1
        
        # Add node features for person nodes
        for local_node_id in sorted(node_features.keys()):
            all_node_features.append(node_features[local_node_id])
            all_graph_indicators.append(graph_counter)
        
        # Create edges for this graph
        if graph_method == 'original':
            edges, star_info = create_bipartite_graph(node_features, person_to_communities, star_expanded=star_expanded)
        else:
            edges = create_graph_structure(node_features, graph_method, k, threshold)
            
        for edge in edges:
            global_edge = (local_to_global[edge[0]], local_to_global[edge[1]])
            all_edges.append(global_edge)
            # Add reverse edge for undirected graph
            all_edges.append((global_edge[1], global_edge[0]))
        
        # Graph label
        all_graph_labels.append(label)
        all_star_info.append(star_info)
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
    feature_dim = len(all_node_features[0]) if all_node_features else 0
    with open(output_path / "README.txt", 'w') as f:
        f.write(f"""SPYDER Dataset - Converted to TUDataset Format

Dataset Information:
- Total graphs: {len(all_graph_labels)}
- Total nodes: {len(all_node_features)}
- Total edges: {len(all_edges)}
- Normal graphs (label 0): {sum(1 for label in all_graph_labels if label == 0)}
- Anomalous graphs (label 1): {sum(1 for label in all_graph_labels if label == 1)}
- Node features: {feature_dim} dimensions per node
- Graph construction method: {graph_method}
- Data format: {'New (dataset_0916)' if use_new_format else 'Old (PRE/POST)'}
- Star-expanded: {star_expanded}

Files:
- SPYDER_A.txt: Edge list (adjacency matrix)
- SPYDER_graph_indicator.txt: Graph membership for each node
- SPYDER_graph_labels.txt: Binary labels for each graph (0=normal, 1=anomalous)
- SPYDER_node_attributes.txt: Node features ({feature_dim} dimensions per node)

Each graph represents one day of communication data, with nodes representing entities
and node features representing message-sending patterns across time bins.
""")
    
    print(f"Conversion complete! Files saved to {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert SPYDER dataset to TUDataset format')
    parser.add_argument('--input', required=True, help='Path to SPYDER dataset')
    parser.add_argument('--output', required=True, help='Output path for TUDataset files')
    parser.add_argument('--method', default='knn', choices=['knn', 'threshold', 'complete', 'original'],
                       help='Graph construction method (default: knn)')
    parser.add_argument('--k', type=int, default=5, help='Number of neighbors for KNN (default: 5)')
    parser.add_argument('--threshold', type=float, default=0.1, help='Similarity threshold (default: 0.1)')
    parser.add_argument('--old-format', action='store_true', help='Use old PRE/POST format instead of new dataset_0916')
    parser.add_argument('--bipartite-matrix', help='Path to bipartite matrix CSV file (for original method)')
    parser.add_argument('--star-expanded', action='store_true', help='Create star-expanded hypergraph representation')
    
    args = parser.parse_args()
    
    convert_spyder_to_tu_format(
        spyder_data_path=args.input,
        output_path=args.output,
        graph_method=args.method,
        k=args.k,
        threshold=args.threshold,
        use_new_format=not args.old_format,
        bipartite_matrix_file=args.bipartite_matrix,
        star_expanded=args.star_expanded
    )