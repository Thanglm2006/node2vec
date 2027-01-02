import random
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from detection import leiden_partition
from node2vec_impl import Node2Vec
from training.dmon_trainer import prepare_dmon_data, train_dmon


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def partition_from_labels(node_ids, labels):
    groups = defaultdict(set)
    for node, label in zip(node_ids, labels):
        groups[int(label)].add(node)
    return list(groups.values())


def modularity(G, partition):
    return nx.community.modularity(G, partition, weight="weight", resolution=1)


def load_graph():
    data_dir = Path(__file__).resolve().parent / "Data" / "football"
    gml = (data_dir / "football.gml").read_text(encoding="utf-8")
    lines = gml.splitlines()
    if lines and lines[0].startswith("Creator "):
        lines = lines[1:]
    return nx.parse_gml(lines, label=None)


def main():
    seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"
    G = load_graph()
    # G = nx.karate_club_graph()
    node_ids = list(G.nodes())

    num_clusters = 16
    runs = 10
    seed_everything(seed)
    dmon_data = prepare_dmon_data(G, node_ids, device)
    node2vec = Node2Vec(
        G,
        p=1.0,
        q=1.0,
        dimension=128,
        walks_per_node=10,
        walk_length=80,
        context_size=5,
        num_communities=G.number_of_nodes(),
    )
    node2vec_data = node2vec.prepare_data(num_negative=5, device=device)
    dmon_scores, dmon_cluster_counts, dmon_losses = [], [], []
    node2vec_scores, node2vec_cluster_counts = [], []

    print(
        f"Device: {device}\nGraph: {G.number_of_nodes()} nodes, "
        f"{G.number_of_edges()} edges\n"
        f"Training DMoN and Node2Vec for {runs} seeds "
        f"(DMoN K={num_clusters}; Node2Vec head K=N)"
    )

    for run in range(runs):
        run_seed = seed + run
        print(f"\nRun {run + 1}/{runs}, seed={run_seed}")

        seed_everything(run_seed)
        dmon_labels, _, dmon_loss, _ = train_dmon(
            dmon_data,
            device,
            num_clusters=num_clusters,
            hidden_dim=512,
            epochs=200,
            lr=0.001,
            dropout=0.5,
            collapse_weight=0.1,
        )
        dmon_partition = partition_from_labels(node_ids, dmon_labels)
        dmon_scores.append(modularity(G, dmon_partition))
        dmon_cluster_counts.append(len(dmon_partition))
        dmon_losses.append(dmon_loss)

        seed_everything(run_seed)
        node2vec.fit(
            num_negative=5,
            batch_size=256,
            epochs=20,
            lr=0.0005,
            lam=1.5,
            beta=0.1,
            mod_every=5,
            edge_batch=50_000,
            warmup_epochs=4,
            loss_type="negative_sampling",
            prepared_data=node2vec_data,
            device=device,
        )
        node2vec_communities = node2vec.get_communities()
        node2vec_labels = [node2vec_communities[node] for node in node_ids]
        node2vec_partition = partition_from_labels(node_ids, node2vec_labels)
        node2vec_scores.append(modularity(G, node2vec_partition))
        node2vec_cluster_counts.append(len(node2vec_partition))

        print(
            f"DMoN Q={dmon_scores[-1]:.6f}, "
            f"Node2Vec+head Q={node2vec_scores[-1]:.6f}"
        )

    leiden_partition_result = leiden_partition(G, seed=seed)
    leiden_q = modularity(G, leiden_partition_result)
    dmon_mean = float(np.mean(dmon_scores))
    node2vec_mean = float(np.mean(node2vec_scores))

    rows = [
        (
            "DMoN (GCN)",
            float(np.mean(dmon_cluster_counts)),
            dmon_mean,
            float(np.std(dmon_scores, ddof=1)),
        ),
        ("Leiden", float(len(leiden_partition_result)), leiden_q, 0.0),
        (
            "Node2Vec + community head",
            float(np.mean(node2vec_cluster_counts)),
            node2vec_mean,
            float(np.std(node2vec_scores, ddof=1)),
        ),
    ]

    print("\nCommunity detection comparison (hard-partition modularity)")
    print(f"{'Method':<23} {'Mean K':>8} {'Mean Q +/- SD':>21} {'Delta vs Leiden':>18} {'Delta vs DMoN':>16}")
    print("-" * 91)
    for method, cluster_count, mean_q, std_q in rows:
        print(
            f"{method:<23} {cluster_count:>8.2f} "
            f"{mean_q:>9.6f} +/- {std_q:<9.6f} "
            f"{mean_q - leiden_q:>+18.6f} {mean_q - dmon_mean:>+16.6f}"
        )
    print(f"\nDMoN mean final training objective: {np.mean(dmon_losses):.6f}")


if __name__ == "__main__":
    main()
