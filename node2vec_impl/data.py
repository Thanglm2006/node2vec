from dataclasses import dataclass

import numpy as np
import torch

from .preprocess import preprocess_transition_probs
from .walk import random_walk


@dataclass(frozen=True)
class PreparedNode2VecData:
    node_ids: tuple
    num_negative: int
    sources: torch.Tensor
    positive_contexts: torch.Tensor
    negatives: torch.Tensor
    graph_src: torch.Tensor
    graph_dst: torch.Tensor
    edge_weight: torch.Tensor
    degree: torch.Tensor

    def to(self, device):
        return PreparedNode2VecData(
            node_ids=self.node_ids,
            num_negative=self.num_negative,
            sources=self.sources.to(device),
            positive_contexts=self.positive_contexts.to(device),
            negatives=self.negatives.to(device),
            graph_src=self.graph_src.to(device),
            graph_dst=self.graph_dst.to(device),
            edge_weight=self.edge_weight.to(device),
            degree=self.degree.to(device),
        )


def prepare_node2vec_data(G, node_ids, node2id, p, q, walks_per_node,
                          walk_length, context_size, num_negative, device):
    alias_edges = preprocess_transition_probs(G, p, q)
    walks = [
        random_walk(G, node, walk_length, alias_edges)
        for _ in range(walks_per_node)
        for node in G.nodes()
    ]
    walk_ids = np.asarray(
        [[node2id[node] for node in walk] for walk in walks],
        dtype=np.int64,
    )

    sources, contexts = [], []
    for offset in range(1, min(context_size, walk_ids.shape[1] - 1) + 1):
        sources.append(walk_ids[:, :-offset].reshape(-1))
        contexts.append(walk_ids[:, offset:].reshape(-1))
    sources = np.concatenate(sources)
    contexts = np.concatenate(contexts)

    counts = np.bincount(walk_ids.reshape(-1), minlength=len(node_ids)).astype(
        np.float64
    )
    noise_probs = counts ** 0.75
    noise_probs /= noise_probs.sum()
    negatives = np.random.choice(
        len(node_ids), size=(len(sources), num_negative), p=noise_probs
    )
    for _ in range(20):
        invalid = (negatives == sources[:, None]) | (negatives == contexts[:, None])
        invalid_count = int(invalid.sum())
        if invalid_count == 0:
            break
        negatives[invalid] = np.random.choice(
            len(node_ids), size=invalid_count, p=noise_probs
        )

    graph_src, graph_dst, weights = [], [], []
    for source, target, edge_data in G.edges(data=True):
        weight = float(edge_data.get("weight", 1.0))
        src_id, dst_id = node2id[source], node2id[target]
        graph_src.extend((src_id, dst_id))
        graph_dst.extend((dst_id, src_id))
        weights.extend((weight, weight))

    graph_src = torch.tensor(graph_src, dtype=torch.long, device=device)
    graph_dst = torch.tensor(graph_dst, dtype=torch.long, device=device)
    edge_weight = torch.tensor(weights, dtype=torch.float32, device=device)
    degree = torch.zeros(len(node_ids), dtype=torch.float32, device=device)
    degree.scatter_add_(0, graph_src, edge_weight)

    return PreparedNode2VecData(
        node_ids=tuple(node_ids),
        num_negative=num_negative,
        sources=torch.as_tensor(sources, dtype=torch.long, device=device),
        positive_contexts=torch.as_tensor(contexts, dtype=torch.long, device=device),
        negatives=torch.as_tensor(negatives, dtype=torch.long, device=device),
        graph_src=graph_src,
        graph_dst=graph_dst,
        edge_weight=edge_weight,
        degree=degree,
    )
