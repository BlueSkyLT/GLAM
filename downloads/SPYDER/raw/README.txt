SPYDER Dataset - Converted to TUDataset Format

Dataset Information:
- Total graphs: 420
- Total nodes: 20580
- Total edges: 372288
- Normal graphs (label 0): 210
- Anomalous graphs (label 1): 210
- Node features: 160 (40 time bins × 4 event types)
- Graph construction method: threshold

Files:
- SPYDER_A.txt: Edge list (adjacency matrix)
- SPYDER_graph_indicator.txt: Graph membership for each node
- SPYDER_graph_labels.txt: Binary labels for each graph (0=normal, 1=anomalous)
- SPYDER_node_attributes.txt: Node features (160 dimensions per node)

Each graph represents one day of communication data, with nodes representing entities
and node features representing message-sending patterns across 40 time bins for 4 event types.
