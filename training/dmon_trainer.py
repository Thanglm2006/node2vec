import math
from dataclasses import dataclass

import torch

from models.dmon import DMoN


@dataclass(frozen=True)
class PreparedDMoNData:
    node_ids: tuple
    features: torch.Tensor
    edge_index: torch.Tensor
    normalized_edge_weight: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    edge_weight: torch.Tensor
    degree: torch.Tensor

    def to(self, device):
        return PreparedDMoNData(
            node_ids=self.node_ids,
            features=self.features.to(device),
            edge_index=self.edge_index.to(device),
            normalized_edge_weight=self.normalized_edge_weight.to(device),
            src=self.src.to(device),
            dst=self.dst.to(device),
            edge_weight=self.edge_weight.to(device),
            degree=self.degree.to(device),
        )


def dmon_objective(assignments, src, dst, edge_weight, degree,
                   collapse_weight=0.1):
    two_m = degree.sum()
    trace = (assignments[src] * assignments[dst]).sum(dim=-1)
    trace = (trace * edge_weight).sum()
    degree_by_cluster = assignments.t() @ degree
    null_model = degree_by_cluster.square().sum() / two_m
    modularity = (trace - null_model) / two_m
    collapse = (
        math.sqrt(assignments.size(1))
        / assignments.size(0)
        * torch.linalg.vector_norm(assignments.sum(dim=0))
        - 1.0
    )
    return -modularity + collapse_weight * collapse, modularity, collapse


def prepare_dmon_data(G, node_ids, device):
    node2id = {node: index for index, node in enumerate(node_ids)}
    src_values, dst_values, weights = [], [], []
    for source, target, data in G.edges(data=True):
        weight = float(data.get("weight", 1.0))
        src = node2id[source]
        dst = node2id[target]
        src_values.extend((src, dst))
        dst_values.extend((dst, src))
        weights.extend((weight, weight))

    src = torch.tensor(src_values, dtype=torch.long, device=device)
    dst = torch.tensor(dst_values, dtype=torch.long, device=device)
    edge_index = torch.stack((src, dst))
    edge_weight = torch.tensor(weights, dtype=torch.float32, device=device)
    degree = torch.zeros(len(node_ids), dtype=torch.float32, device=device)
    degree.scatter_add_(0, src, edge_weight)
    inv_sqrt_degree = degree.clamp_min(1e-12).rsqrt()
    normalized_edge_weight = (
        edge_weight * inv_sqrt_degree[src] * inv_sqrt_degree[dst]
    )
    features = torch.eye(len(node_ids), dtype=torch.float32, device=device)
    return PreparedDMoNData(
        node_ids=tuple(node_ids),
        features=features,
        edge_index=edge_index,
        normalized_edge_weight=normalized_edge_weight,
        src=src,
        dst=dst,
        edge_weight=edge_weight,
        degree=degree,
    )


def train_dmon(data, device, num_clusters=16, hidden_dim=512,
               epochs=200, lr=0.001, dropout=0.5, collapse_weight=0.1):
    data = data.to(device)
    features = data.features
    edge_index = data.edge_index
    normalized_edge_weight = data.normalized_edge_weight
    src, dst = data.src, data.dst
    edge_weight, degree = data.edge_weight, data.degree

    model = DMoN(
        num_nodes=len(data.node_ids),
        num_clusters=num_clusters,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        assignments = model(features, edge_index, normalized_edge_weight)
        loss, modularity, collapse = dmon_objective(
            assignments,
            src,
            dst,
            edge_weight,
            degree,
            collapse_weight=collapse_weight,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append((loss.item(), modularity.item(), collapse.item()))

    model.eval()
    with torch.no_grad():
        assignments = model(features, edge_index, normalized_edge_weight)
        loss, modularity, collapse = dmon_objective(
            assignments,
            src,
            dst,
            edge_weight,
            degree,
            collapse_weight=collapse_weight,
        )
    labels = assignments.argmax(dim=-1).cpu().numpy()
    return labels, modularity.item(), loss.item(), history
