import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BatchNorm1d
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool

# Import hypergraph components
try:
    from hypergraph_gnn import HypergraphGNN, create_node_types_tensor, extract_person_features
    HYPERGRAPH_AVAILABLE = True
except ImportError:
    HYPERGRAPH_AVAILABLE = False


# Step 1: build GIN model, we should also test SGC

class GIN(nn.Module)::
    """
    GIN model with optional hypergraph support.
    
    Note: batch normalization can prevent divergence maybe, take care of this later. 
    """
    def __init__(self,  nfeat, nhid, nlayer, dropout=0, act=ReLU(), bias=False, 
                 hypergraph_mode=False, **kwargs):
        super(GIN, self).__init__()
        self.norm = BatchNorm1d
        self.nlayer = nlayer
        self.act = act
        self.hypergraph_mode = hypergraph_mode and HYPERGRAPH_AVAILABLE
        self.pooling = global_mean_pool
        self.dropout = nn.Dropout(dropout)

        if self.hypergraph_mode:
            # Use hypergraph GNN layers
            self.transform = Sequential(Linear(nfeat, nhid), self.norm(nhid))
            self.hypergraph_gnn = HypergraphGNN(
                in_features=nhid,
                hidden_features=nhid,
                out_features=nhid,
                num_layers=nlayer,
                dropout=dropout
            )
        else:
            # Use standard GIN layers
            self.transform = Sequential(Linear(nfeat, nhid), self.norm(nhid))
            
            self.convs = nn.ModuleList()
            self.nns = nn.ModuleList()
            self.bns = nn.ModuleList()

            for i in range(nlayer):
                self.nns.append(Sequential(Linear(nhid, nhid, bias=bias), 
                                           act, Linear(nhid, nhid, bias=bias)))
                self.convs.append(GINConv(self.nns[-1]))
                self.bns.append(self.norm(nhid))

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = self.transform(x) # weird as normalization is applying to all nodes in database
        # maybe a better way is to normalize the mean of each graph, and then apply transformation
        # to each groups * 
        
        if self.hypergraph_mode:
            # Hypergraph mode: need to handle person vs community nodes
            # Assume node types are stored in data.node_types or infer from features
            if hasattr(data, 'node_types'):
                node_types = data.node_types
            else:
                # Infer node types: community nodes have all-zero features
                node_types = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
                # If a node has all zero features, it's likely a community hypernode
                zero_mask = (x.sum(dim=1) == 0)
                node_types[zero_mask] = 1
            
            # Apply hypergraph GNN
            x = self.hypergraph_gnn(x, edge_index, node_types)
            
            # For graph-level tasks, only use person node features
            emb_list = []
            for g in range(data.num_graphs):
                graph_mask = (batch == g)
                graph_x = x[graph_mask]
                graph_node_types = node_types[graph_mask]
                
                # Extract only person nodes for this graph
                person_mask = (graph_node_types == 0)
                if person_mask.any():
                    person_features = graph_x[person_mask]
                    emb_list.append(person_features)
                else:
                    # Fallback: use all nodes if no person nodes found
                    emb_list.append(graph_x)
            
        else:
            # Standard GIN mode
            #embed = self.pooling(x, batch)
            #std = torch.sqrt(self.pooling((x - embed[batch])**2, batch))
            #graph_embeds = [embed]
            #graph_stds = [std]
            # can I also record the distance to center, which is the variance?
            for i in range(self.nlayer):
                x = self.dropout(x)
                x = self.convs[i](x, edge_index)
                x = self.act(x)
                x = self.bns[i](x)
                #embed = self.pooling(x, batch) # embed is the center of nodes
                #std = torch.sqrt(self.pooling((x - embed[batch])**2, batch))
                #graph_embeds.append(embed)
                #graph_stds.append(std)

            emb_list = []
            for g in range(data.num_graphs):
                emb = x[data.batch==g]
                emb_list.append(emb)
        
        #graph_embeds = torch.stack(graph_embeds)
        #graph_stds = torch.stack(graph_stds)

        return emb_list