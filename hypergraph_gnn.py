#!/usr/bin/env python3
"""
Hypergraph GNN layers for star-expanded bipartite graph message passing.

This module implements specialized GNN layers for hypergraph neural networks
using the star-expanded bipartite representation where:
- Person nodes (V) connect to community hypernodes (E)
- Message passing follows V→E and E→V patterns

Author: GitHub Copilot Assistant
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict


class HypergraphConv(nn.Module):
    """
    Hypergraph Convolution layer for star-expanded bipartite graphs.
    
    Implements two-stage message passing:
    1. V→E: Person nodes send messages to community hypernodes
    2. E→V: Community hypernodes send messages back to person nodes
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(HypergraphConv, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        
        # Linear layers for V→E and E→V message passing
        self.lin_v2e = nn.Linear(in_features, out_features, bias=bias)
        self.lin_e2v = nn.Linear(out_features, out_features, bias=bias)
        
        # Optional normalization layers
        self.norm_v2e = nn.LayerNorm(out_features)
        self.norm_e2v = nn.LayerNorm(out_features)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        """Initialize parameters."""
        nn.init.xavier_uniform_(self.lin_v2e.weight)
        nn.init.xavier_uniform_(self.lin_e2v.weight)
        if self.lin_v2e.bias is not None:
            nn.init.zeros_(self.lin_v2e.bias)
        if self.lin_e2v.bias is not None:
            nn.init.zeros_(self.lin_e2v.bias)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                node_types: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with V→E→V message passing.
        
        Args:
            x: Node features [num_nodes, in_features]
            edge_index: Edge connectivity [2, num_edges] 
            node_types: Node type indicators [num_nodes] (0=person, 1=community)
            
        Returns:
            Updated node features [num_nodes, out_features]
        """
        num_nodes = x.size(0)
        
        # Separate person and community nodes
        person_mask = (node_types == 0)
        community_mask = (node_types == 1)
        
        # Initialize output features
        out = torch.zeros(num_nodes, self.out_features, device=x.device)
        
        # Stage 1: V→E (Person to Community)
        # Transform person features
        person_features = self.lin_v2e(x[person_mask])
        person_features = self.norm_v2e(person_features)
        person_features = F.relu(person_features)
        
        # Aggregate person messages to communities
        if community_mask.any():
            # For each community, aggregate messages from connected persons
            community_features = torch.zeros(community_mask.sum(), self.out_features, device=x.device)
            
            # Get edges from persons to communities
            person_indices = torch.where(person_mask)[0]
            community_indices = torch.where(community_mask)[0]
            
            # Create mapping from global to local indices
            person_global_to_local = {global_idx.item(): local_idx for local_idx, global_idx in enumerate(person_indices)}
            community_global_to_local = {global_idx.item(): local_idx for local_idx, global_idx in enumerate(community_indices)}
            
            # Aggregate messages
            edge_weights = torch.ones(edge_index.size(1), device=x.device)
            
            for edge_idx in range(edge_index.size(1)):
                src, dst = edge_index[0, edge_idx].item(), edge_index[1, edge_idx].item()
                
                # V→E: person to community
                if src in person_global_to_local and dst in community_global_to_local:
                    local_person = person_global_to_local[src]
                    local_community = community_global_to_local[dst]
                    community_features[local_community] += person_features[local_person]
                    
                # E→V will be handled in stage 2
            
            # Apply activation to community features
            community_features = F.relu(community_features)
            
            # Stage 2: E→V (Community to Person)
            # Transform community features
            community_features = self.lin_e2v(community_features)
            community_features = self.norm_e2v(community_features)
            
            # Aggregate community messages back to persons
            person_aggregated = torch.zeros_like(person_features)
            person_counts = torch.zeros(person_features.size(0), device=x.device)
            
            for edge_idx in range(edge_index.size(1)):
                src, dst = edge_index[0, edge_idx].item(), edge_index[1, edge_idx].item()
                
                # E→V: community to person (reverse direction)
                if dst in person_global_to_local and src in community_global_to_local:
                    local_person = person_global_to_local[dst]
                    local_community = community_global_to_local[src]
                    person_aggregated[local_person] += community_features[local_community]
                    person_counts[local_person] += 1
            
            # Normalize by number of connections
            person_counts = torch.clamp(person_counts, min=1)
            person_aggregated = person_aggregated / person_counts.unsqueeze(1)
            
            # Update output
            out[person_mask] = person_aggregated
            out[community_mask] = community_features
            
        else:
            # No communities, just pass through transformed person features
            out[person_mask] = person_features
            
        return out


class HypergraphGNN(nn.Module):
    """
    Multi-layer Hypergraph GNN for star-expanded bipartite graphs.
    """
    
    def __init__(self, in_features: int, hidden_features: int, out_features: int,
                 num_layers: int = 2, dropout: float = 0.1):
        super(HypergraphGNN, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # First layer
        self.layers.append(HypergraphConv(in_features, hidden_features))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(HypergraphConv(hidden_features, hidden_features))
            
        # Output layer
        if num_layers > 1:
            self.layers.append(HypergraphConv(hidden_features, out_features))
        else:
            # Single layer case
            self.layers[0] = HypergraphConv(in_features, out_features)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                node_types: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through multiple hypergraph convolution layers.
        
        Args:
            x: Node features [num_nodes, in_features]
            edge_index: Edge connectivity [2, num_edges]
            node_types: Node type indicators [num_nodes] (0=person, 1=community)
            
        Returns:
            Final node features [num_nodes, out_features]
        """
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, node_types)
            
            # Apply dropout to all but last layer
            if i < len(self.layers) - 1:
                x = F.dropout(x, p=self.dropout, training=self.training)
                
        return x


def create_node_types_tensor(num_person_nodes: int, num_community_nodes: int,
                            device: torch.device = None) -> torch.Tensor:
    """
    Create node type tensor for hypergraph.
    
    Args:
        num_person_nodes: Number of person nodes
        num_community_nodes: Number of community hypernodes
        device: Device to create tensor on
        
    Returns:
        Node type tensor [num_total_nodes] where 0=person, 1=community
    """
    if device is None:
        device = torch.device('cpu')
        
    person_types = torch.zeros(num_person_nodes, dtype=torch.long, device=device)
    community_types = torch.ones(num_community_nodes, dtype=torch.long, device=device)
    
    return torch.cat([person_types, community_types])


def extract_person_features(node_features: torch.Tensor, 
                          node_types: torch.Tensor) -> torch.Tensor:
    """
    Extract features for person nodes only (excluding community hypernodes).
    
    Args:
        node_features: All node features [num_nodes, features]
        node_types: Node type tensor [num_nodes]
        
    Returns:
        Person node features only [num_person_nodes, features]
    """
    person_mask = (node_types == 0)
    return node_features[person_mask]