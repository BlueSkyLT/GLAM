SPYDER Dataset - Converted to TUDataset Format

Dataset Information:
- Total graphs: 210
- Total nodes: 10290
- Total edges: 102870
- Normal graphs (label 0): 179
- Anomalous graphs (label 1): 31
- Node features: 40 dimensions per node
- Graph construction method: knn
- Data format: New (dataset_0916)
- Star-expanded: False

Files:
- SPYDER_A.txt: Edge list (adjacency matrix)
- SPYDER_graph_indicator.txt: Graph membership for each node
- SPYDER_graph_labels.txt: Binary labels for each graph (0=normal, 1=anomalous)
- SPYDER_node_attributes.txt: Node features (40 dimensions per node)

Each graph represents one day of communication data, with nodes representing entities
and node features representing message-sending patterns across time bins.
