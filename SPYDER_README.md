# SPYDER Dataset Integration with GLAM

This document provides complete instructions for converting your SPYDER time-series dataset to work with the GLAM (Graph-Level Anomaly Detection) algorithm.

## Overview

The SPYDER dataset contains time-series communication data organized as:
- **PRE folder**: Normal communication patterns (training data)
- **POST folder**: Anomalous communication patterns (detection data)
- **4 event types per day**: Each day has 4 CSV files representing different message types
- **40 time bins per day**: Each CSV contains message counts across 40 time bins

The conversion transforms this time-series data into graph format suitable for GLAM:
- Each day becomes a separate graph
- Each person/node has 160 features (40 time bins × 4 event types)
- Graph structure is created using k-nearest neighbors based on feature similarity
- Normal days get label 0, anomalous days get label 1

## Prerequisites

Install required dependencies:
```bash
pip install torch torch-geometric pandas scikit-learn matplotlib
```

For full GLAM training functionality, also install:
```bash
pip install torch-scatter torch-sparse torch-cluster
```

## Quick Start

### 1. Convert SPYDER Data to GLAM Format

```bash
# Convert with default settings (k-nearest neighbors graph construction)
python convert_spyder_to_tu_format.py

# Or specify custom parameters
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_210_runs/rvek \
    --output downloads/SPYDER/raw \
    --graph_method knn \
    --k 5
```

### 2. Test Dataset Loading

```bash
python test_spyder_dataset.py
```

### 3. Train GLAM Model

```bash
# Basic training
python main.py --data=SPYDER --use_node_attr --ignore_node_labels

# With custom parameters
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=150 --aggregation=MMD
```

## Conversion Script Options

The `convert_spyder_to_tu_format.py` script supports several options:

### Input/Output Options
- `--input, -i`: Path to spyder dataset folder (default: `data/spyder_data/dataset_210_runs/rvek`)
- `--output, -o`: Output path for converted files (default: `downloads/SPYDER/raw`)

### Graph Construction Methods
- `--graph_method, -m`: Method for creating graph structure
  - `knn`: k-nearest neighbors (recommended)
  - `threshold`: Similarity threshold-based connections
  - `complete`: Fully connected graphs
- `--k`: Number of neighbors for KNN method (default: 5)
- `--threshold`: Similarity threshold for threshold method (default: 0.1)

### Examples

```bash
# Use threshold-based graph construction
python convert_spyder_to_tu_format.py --graph_method threshold --threshold 0.2

# Use more neighbors in KNN
python convert_spyder_to_tu_format.py --graph_method knn --k 10

# Convert to custom output directory
python convert_spyder_to_tu_format.py --output my_custom_output/SPYDER/raw
```

## GLAM Training Options

Once converted, use GLAM with these recommended settings for SPYDER:

### Essential Parameters
- `--data=SPYDER`: Use the converted SPYDER dataset
- `--use_node_attr`: Use node attributes (the 160-dimensional time-series features)
- `--ignore_node_labels`: Don't use node labels (we only have graph-level labels)

### Training Parameters
- `--lr`: Learning rate (try 0.001 or 0.01)
- `--epochs`: Number of training epochs (default: 150)
- `--aggregation`: Aggregation method (`MMD` or `Mean`)
- `--hidden_dim`: Hidden dimension size (default: 64)
- `--num_layers`: Number of GIN layers (default: 1)

### Example Training Commands

```bash
# Basic anomaly detection
python main.py --data=SPYDER --use_node_attr --ignore_node_labels

# With MMD aggregation (recommended for anomaly detection)
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --aggregation=MMD --lr=0.001

# With Mean aggregation
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --aggregation=Mean --lr=0.001

# Longer training with larger model
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=300 --hidden_dim=128 --num_layers=2
```

## Dataset Statistics

After conversion, your SPYDER dataset will have:
- **420 graphs total** (210 normal + 210 anomalous)
- **~49 nodes per graph on average** (varies by day)
- **160 features per node** (40 time bins × 4 event types)
- **Binary labels**: 0 = normal, 1 = anomalous

## Output Files

The conversion creates these files in TUDataset format:
- `SPYDER_A.txt`: Edge list (graph connectivity)
- `SPYDER_graph_indicator.txt`: Graph membership for each node
- `SPYDER_graph_labels.txt`: Binary labels for each graph
- `SPYDER_node_attributes.txt`: 160-dimensional node features
- `README.txt`: Dataset information

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure all dependencies are installed
2. **Memory issues**: The dataset is large; ensure sufficient RAM
3. **Graph construction too slow**: Try reducing `--k` parameter or use `threshold` method

### Performance Tips

1. **Graph construction**: 
   - `knn` with k=5 is usually optimal
   - `threshold` can be faster for large datasets
   - `complete` creates dense graphs (slower training)

2. **Training**:
   - Start with `--lr=0.001` and `--aggregation=MMD`
   - Use `--epochs=150` initially, increase if needed
   - Monitor train/test split: should have normal examples in training, mixed in testing

### Validation

Run the test script to verify everything works:
```bash
python test_spyder_dataset.py
```

Expected output:
```
✓ Features: 160
✓ Train size: 111
✓ Test size: 107
✓ SPYDER dataset loaded successfully with GLAM!
✓ All tests passed!
```

## Advanced Usage

### Custom Graph Construction

You can modify the `create_graph_structure()` function in `convert_spyder_to_tu_format.py` to implement custom graph construction methods based on your domain knowledge.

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

| Dataset | Graphs | Avg Nodes | Features | Task |
|---------|--------|-----------|----------|------|
| PROTEINS | 1113 | 39.1 | 3 | Classification |
| COLLAB | 5000 | 74.5 | 0 | Classification |
| **SPYDER** | **420** | **~49** | **160** | **Anomaly Detection** |

SPYDER is unique in that it:
- Has rich node features (160-dim time-series)
- Is designed for anomaly detection (not classification)
- Has temporal structure encoded in features
- Has balanced normal/anomalous split

This makes it an excellent testbed for graph-level anomaly detection methods!