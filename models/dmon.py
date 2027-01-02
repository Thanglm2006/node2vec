import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class DMoN(nn.Module):
    """DMoN assignment network with SELU GCN layers and skip connections."""

    def __init__(self, num_nodes, num_clusters=16, hidden_dim=512, dropout=0.5):
        super().__init__()
        self.input_layer = GCNConv(
            num_nodes,
            hidden_dim,
            normalize=False,
            add_self_loops=False,
            bias=False,
        )
        self.input_skip = nn.Linear(num_nodes, hidden_dim, bias=False)
        self.assignment_layer = GCNConv(
            hidden_dim,
            num_clusters,
            normalize=False,
            add_self_loops=False,
            bias=False,
        )
        self.assignment_skip = nn.Linear(hidden_dim, num_clusters, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, edge_index, normalized_edge_weight):
        hidden = F.selu(
            self.input_layer(features, edge_index, normalized_edge_weight)
            + self.input_skip(features)
        )
        logits = F.selu(
            self.assignment_layer(hidden, edge_index, normalized_edge_weight)
            + self.assignment_skip(hidden)
        )
        return F.softmax(self.dropout(logits), dim=-1)
