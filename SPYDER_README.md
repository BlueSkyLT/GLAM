# SPYDER Dataset Integration with GLAM

This document provides complete instructions for converting your SPYDER time-series dataset to work with the GLAM (Graph-Level Anomaly Detection) algorithm, including support for new dataset formats, hypergraph representations, and enhanced evaluation metrics.

## Overview

The SPYDER dataset contains time-series communication data organized in two formats:

### New Format (dataset_0916)
- **train/ folder**: Normal communication patterns (training data)
- **test/PRE/ folder**: Normal communication patterns (positive test samples)  
- **test/POST/ folder**: Anomalous communication patterns (negative test samples)
- **Consolidated format**: Each day has one `run_xxx_all_events.csv` file
- **40 time bins per day**: Each CSV contains message counts across 40 time bins

### Legacy Format (dataset_210_runs)
- **PRE folder**: Normal communication patterns (training data)
- **POST folder**: Anomalous communication patterns (detection data)
- **4 event types per day**: Each day has 4 CSV files representing different message types
- **40 time bins per day**: Each CSV contains message counts across 40 time bins

The conversion transforms this time-series data into graph format suitable for GLAM:
- Each day becomes a separate graph
- Each person/node has 40 features (new format) or 160 features (legacy format: 40 time bins × 4 event types)
- Graph structure can be created using various methods including bipartite person-community mappings
- Normal days get label 0, anomalous days get label 1
- Balanced test set with equal positive and negative samples

## Prerequisites

Install required dependencies:
```bash
pip install torch torch-geometric pandas scikit-learn matplotlib
```

For full GLAM training functionality, also install (optional):
```bash
pip install torch-scatter torch-sparse torch-cluster
```

## Quick Start

### Basic Conversion (New Format)
```bash
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER/raw \
    --method knn
```

### Original Bipartite Graph Construction
```bash
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER_BIPARTITE/raw \
    --method original \
    --bipartite-matrix data/spyder_data/bipartite_matrix_pre.csv
```

### Star-Expanded Hypergraph
```bash
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER_HYPERGRAPH/raw \
    --method original \
    --bipartite-matrix data/spyder_data/bipartite_matrix_pre.csv \
    --star-expanded
```

### Legacy Format Support
```bash
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_210_runs \
    --output downloads/SPYDER_LEGACY/raw \
    --method knn \
    --old-format
```

### Test Dataset Loading

```bash
python test_spyder_dataset.py
```

### Train GLAM Model

```bash
# Basic training with new metrics
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=150 --aggregation=MMD

# With hypergraph mode (requires star-expanded dataset)
python main.py --data=SPYDER_HYPERGRAPH --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=150 --aggregation=MMD --hypergraph
```

## Conversion Script Options

The `convert_spyder_to_tu_format.py` script supports several options:

### Input/Output Options
- `--input`: Path to SPYDER dataset folder
- `--output`: Output path for TUDataset format files

### Graph Construction Methods
- `--method`: Graph construction method
  - `knn`: K-nearest neighbors based on feature similarity (default)
  - `threshold`: Threshold-based similarity connections
  - `complete`: Fully connected graph
  - `original`: Use bipartite person-community mapping from CSV
- `--k`: Number of neighbors for KNN method (default: 5)
- `--threshold`: Similarity threshold for threshold method (default: 0.1)

### Bipartite and Hypergraph Options
- `--bipartite-matrix`: Path to bipartite matrix CSV file (required for 'original' method)
- `--star-expanded`: Create star-expanded hypergraph representation
- `--old-format`: Use legacy PRE/POST format instead of new dataset_0916

### Examples

#### Feature-based Graph Construction
```bash
# K-nearest neighbors (k=10)
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER_KNN/raw \
    --method knn --k 10

# Threshold-based connections
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER_THRESH/raw \
    --method threshold --threshold 0.05
```

#### Bipartite Graph Construction
```bash
# Standard bipartite (persons connected if they share communities)
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER_BIPARTITE/raw \
    --method original \
    --bipartite-matrix data/spyder_data/bipartite_matrix_pre.csv

# Star-expanded hypergraph (persons + community hypernodes)
python convert_spyder_to_tu_format.py \
    --input data/spyder_data/dataset_0916 \
    --output downloads/SPYDER_HYPERGRAPH/raw \
    --method original \
    --bipartite-matrix data/spyder_data/bipartite_matrix_pre.csv \
    --star-expanded
```

## GLAM Training Options

### Enhanced Evaluation Metrics
The updated GLAM now reports four metrics:
- **ROC-AUC**: Area under the ROC curve
- **Average Precision (AP)**: Area under the precision-recall curve  
- **Accuracy**: Classification accuracy using distance-based thresholding
- **F1-Score**: Harmonic mean of precision and recall

### Dataset Types and Training

#### Standard Graph Training
```bash
# Basic anomaly detection with new metrics
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --lr=0.001 --epochs=150

# With MMD aggregation (recommended for anomaly detection)
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --aggregation=MMD --lr=0.001 --epochs=150

# With Mean aggregation
python main.py --data=SPYDER --use_node_attr --ignore_node_labels \
    --aggregation=Mean --lr=0.001 --epochs=150
```

#### Bipartite Graph Training
```bash
# Train on bipartite graphs (persons connected via shared communities)
python main.py --data=SPYDER_BIPARTITE --use_node_attr --ignore_node_labels \
    --aggregation=MMD --lr=0.001 --epochs=150
```

#### Hypergraph Training
```bash
# Train with hypergraph GNN on star-expanded representation
python main.py --data=SPYDER_HYPERGRAPH --use_node_attr --ignore_node_labels \
    --aggregation=MMD --lr=0.001 --epochs=150 --hypergraph

# Longer training with larger model for hypergraphs
python main.py --data=SPYDER_HYPERGRAPH --use_node_attr --ignore_node_labels \
    --aggregation=MMD --lr=0.001 --epochs=300 --hidden_dim=128 --layers=3 --hypergraph
```

### Key Training Parameters
- `--data`: Dataset name (SPYDER, SPYDER_BIPARTITE, SPYDER_HYPERGRAPH, etc.)
- `--use_node_attr`: Use continuous node features (required for SPYDER datasets)
- `--ignore_node_labels`: Don't use discrete node labels (recommended for SPYDER)
- `--aggregation`: Graph-level aggregation method (MMD or Mean)
- `--hypergraph`: Enable hypergraph GNN mode (only for star-expanded datasets)
- `--lr`: Learning rate (0.001 works well for SPYDER)
- `--epochs`: Number of training epochs
- `--hidden_dim`: Hidden layer dimension
- `--layers`: Number of GNN layers

## Dataset Statistics

The new dataset format (dataset_0916) provides:
- **210 graphs total** (179 normal + 31 anomalous) 
- **Balanced test set**: Equal positive and negative samples in test split
- **~49 nodes per graph on average** (varies by day)
- **40 features per node** (new format) or **160 features per node** (legacy format)
- **Binary labels**: 0 = normal, 1 = anomalous

### Dataset Distribution
- **Training**: Normal graphs from train/ folder
- **Test Positive**: Normal graphs from test/PRE/ folder  
- **Test Negative**: Anomalous graphs from test/POST/ folder

### Graph Types by Construction Method
- **KNN/Threshold**: Feature-similarity based connections
- **Bipartite**: Persons connected if they share communities
- **Star-Expanded**: Persons + community hypernodes with bipartite connections

## Output Files

The conversion creates these files in TUDataset format:
- `SPYDER_A.txt`: Edge list (graph connectivity)
- `SPYDER_graph_indicator.txt`: Graph membership for each node
- `SPYDER_graph_labels.txt`: Binary labels for each graph (0=normal, 1=anomalous)
- `SPYDER_node_attributes.txt`: Node features (40 or 160 dimensions per node)
- `README.txt`: Dataset information

## Hypergraph Message Passing

For star-expanded hypergraphs, the system implements specialized message passing:

### V→E (Person to Community)
1. Person nodes send messages to their connected community hypernodes
2. Community hypernodes aggregate messages from all connected persons
3. Allows modeling of community-level patterns

### E→V (Community to Person)  
1. Community hypernodes send messages back to connected person nodes
2. Person nodes aggregate messages from all communities they belong to
3. Enables person-level predictions informed by community context

### Two-Stage Processing
Each hypergraph GNN layer performs both V→E and E→V message passing sequentially, allowing rich information flow between the person and community levels of the hypergraph.

## Model Selection

After training, use GLAM's model selection tools with the new metrics:
```bash
python model_selection.py --data=SPYDER --aggregation=MMD
```

The model selection now reports accuracy and F1-score in addition to ROC-AUC and Average Precision.

## Advanced Usage

### Custom Graph Construction

You can modify the `create_graph_structure()` function in `convert_spyder_to_tu_format.py` to implement custom graph construction methods based on your domain knowledge.

### Feature Engineering

The current conversion uses raw time-bin counts. You could modify `load_day_data()` to add feature engineering:
- Normalize features
- Add derived features (e.g., total activity, peak times)
- Use different aggregation methods

### Bipartite Matrix Format

The bipartite matrix CSV should have:
- First column: Community IDs (h0, h1, h2, ...)
- Remaining columns: Person IDs (p0, p1, p2, ...)
- Cell values: 1 if person belongs to community, 0 otherwise

Example:
```csv
,p0,p1,p2,p3,p4
h0,1,0,0,1,0
h1,0,0,1,0,0
h2,0,0,0,0,1
```

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure all dependencies are installed
2. **Memory issues**: The dataset is large; ensure sufficient RAM  
3. **Graph construction too slow**: Try reducing `--k` parameter or use `threshold` method
4. **Hypergraph errors**: Ensure star-expanded dataset and `--hypergraph` flag are used together

### Performance Tips

1. **Graph construction**: 
   - `knn` with k=5 is usually optimal for feature-based graphs
   - `original` method uses domain knowledge for better performance
   - `star-expanded` works best with hypergraph GNN mode

2. **Training**:
   - Start with `--lr=0.001` and `--aggregation=MMD`
   - Use `--epochs=150` initially, increase if needed
   - Monitor all four metrics: ROC-AUC, AP, Accuracy, F1-score

### Validation

Run the test script to verify everything works:
```bash
python test_spyder_dataset.py
```

Expected output with new format:
```
✓ Features: 40
✓ Train size: 179  
✓ Test size: 31
✓ SPYDER dataset loaded successfully with GLAM!
✓ All tests passed!
```

## Comparison with Original Datasets

SPYDER dataset characteristics vs. GLAM's standard datasets:

| Dataset | Graphs | Avg Nodes | Features | Task | Graph Type |
|---------|--------|-----------|----------|------|------------|
| PROTEINS | 1113 | 39.1 | 3 | Classification | Standard |
| COLLAB | 5000 | 74.5 | 0 | Classification | Standard |
| **SPYDER (New)** | **210** | **~49** | **40** | **Anomaly Detection** | **Feature/Bipartite/Hypergraph** |

SPYDER is unique in that it:
- Has rich node features (40-dim or 160-dim time-series)
- Is designed for anomaly detection (not classification)
- Has temporal structure encoded in features
- Has balanced test set with positive/negative samples
- Supports multiple graph construction methods including hypergraphs
- Provides comprehensive evaluation with 4 metrics (ROC-AUC, AP, Accuracy, F1)

This makes it an excellent testbed for graph-level anomaly detection methods and hypergraph neural networks!