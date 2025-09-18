# SPYDER Dataset Integration with GLAM

This document provides complete instructions for converting your SPYDER time-series dataset to work with the GLAM (Graph-Level Anomaly Detection) algorithm.

## Overview

The SPYDER dataset contains time-series communication data described in `../spyder_data/dataset_description.md`. 

The conversion transforms spyder data into graph format suitable for GLAM:
- Each day becomes a separate graph
- Each person/node has 40 features (40 time bins)
- Graph structure is created based on the bipartite hypergraph representation in `../spyder_data/spyder_hypergraph_description.md`, as well as other methods like k-nearest neighbors, or complete graphs.
- Normal days get label 0, anomalous days get label 1


## Quick Start

### 1. Convert SPYDER Data to GLAM Format

```bash

python convert_spyder_data.py \
    --input ../spyder_data/dataset_0916 \
    --output spyder_clique \
    --graph_method clique \
```


### 3. Train GLAM Model

```bash
# Basic training
python main.py --data=spyder_clique --use_node_attr --ignore_node_labels

# With custom parameters
python main.py --data=spyder_clique --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=150 --aggregation=MMD
```

## Conversion Script Options

The `convert_spyder_data.py` script supports several options:

### Input/Output Options
- `--input, -i`: Path to spyder dataset folder (default: `../spyder_data/dataset_0916/`)
- `--output, -o`: Output path for converted files (default: `spyder_<graph_method>/`)

### Graph Construction Methods
- `--graph_method, -m`: Method for creating graph structure
  - `clique`: Clique expansion of the bipartite hypergraph, where each community forms a fully connected subgraph, two nodes are connected if they share a community (see `spyder_hypergraph_description.md` for details)
  - `star`: Expands the bipartite hypergraph as star expansion, which can be used in GNNs that support bipartite graphs (see `spyder_hypergraph_description.md` for details)
  - `knn`: k-nearest neighbors, for simple graphs based on feature similarity
  - `complete`: Fully connected graphs
- `--k`: Number of neighbors for KNN method (default: 5)


### Examples

```bash

# Use more neighbors in KNN
python convert_spyder_data.py --graph_method knn --k 5 --output spyder_knn

# Convert to custom output directory
python convert_spyder_data.py --output spyder_clique --graph_method clique
```

## GLAM Training Options

Once converted, use GLAM with these recommended settings for SPYDER:

### Essential Parameters
- `--data=<dataset_name>`: Use the converted SPYDER dataset
- `--use_node_attr`: Use node attributes (the 40-dimensional time-series features)
- `--ignore_node_labels`: Don't use node labels (we only have graph-level labels)

### Training Parameters
- `--lr`: Learning rate (try 0.001 or 0.01)
- `--epochs`: Number of training epochs (default: 150)
- `--aggregation`: Aggregation method (`MMD` or `Mean`)
- `--hidden_dim`: Hidden dimension size (default: 64)
- `--num_layers`: Number of GIN layers (default: 1)
- `--hypergraph`: Use hypergraph layers (if using `star` graph construction)

### Example Training Commands

```bash
# Basic anomaly detection
python main.py --data=<dataset_name> --use_node_attr --ignore_node_labels

# With MMD aggregation (recommended for anomaly detection)
python main.py --data=<dataset_name> --use_node_attr --ignore_node_labels \
    --aggregation=MMD --lr=0.001

# With Mean aggregation
python main.py --data=<dataset_name> --use_node_attr --ignore_node_labels \
    --aggregation=Mean --lr=0.001

# Longer training with larger model
python main.py --data=<dataset_name> --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=300 --hidden_dim=128 --num_layers=2
```

## Dataset Statistics

After conversion, your SPYDER dataset will have:
- **210 graphs total** (179 normal + 31 anomalous)
- **50 nodes per graph** (fixed set of 50 persons)
- **40 features per node** (40 time bins)
- **Binary labels for graphs**: 0 = normal, 1 = anomalous

## Output Files

### Converted Files
- `spyder_clique/`: Contains the converted dataset in clique format.
- `spyder_knn/`: Contains the converted dataset in KNN format.

## Troubleshooting

### Common Issues
- Ensure the input dataset path is correct.
- Check for missing dependencies in the environment.


### Performance Tips


### Validation

Run the test script to verify everything works:
```bash
python test_spyder_dataset.py
```

Expected output:
```
✓ Features: 40
✓ Train size: 147
✓ Test size: 63
✓ SPYDER dataset loaded successfully with GLAM!
✓ All tests passed!
```

## Advanced Usage

### Custom Graph Construction

You can modify the `create_graph_structure()` function in `convert_spyder_data.py` to implement custom graph construction methods based on your domain knowledge.

### Feature Engineering

The current conversion uses raw time-bin counts. You could modify `load_day_data()` to add feature engineering:
- Normalize features
- Add derived features (e.g., total activity, peak times)
- Use different aggregation methods

### Model Selection

After training, use GLAM's model selection tools:
```bash
python model_selection.py --data=SPYDER --aggregation=MMD
```

## Comparison with Original Datasets

SPYDER dataset characteristics vs. GLAM's standard datasets:

