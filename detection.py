import random
import networkx as nx
import numpy as np
import torch
from sklearn.cluster import KMeans
from node2vec_impl import Node2Vec
from collections import defaultdict
from pathlib import Path



def leiden_partition(G, seed=42):
    """Run Leiden through python-igraph and return NetworkX-style groups."""
    try:
        import igraph as ig
        import leidenalg
    except ImportError as exc:
        raise RuntimeError(
            "Leiden requires python-igraph and leidenalg. "
            "Install them with: pip install igraph leidenalg"
        ) from exc

    node_ids = list(G.nodes())
    node2id = {node: idx for idx, node in enumerate(node_ids)}
    edges = [(node2id[u], node2id[v]) for u, v in G.edges()]
    weights = [data.get("weight", 1.0) for _, _, data in G.edges(data=True)]

    ig_graph = ig.Graph(
        n=len(node_ids),
        edges=edges,
        directed=G.is_directed(),
    )
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.ModularityVertexPartition,
        weights=weights,
        seed=seed,
    )

    return [{node_ids[idx] for idx in community} for community in partition]


def main():
    # Reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
    
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"
    print(f"Device: {device}")

    # G = nx.karate_club_graph()
    # other graph option:
    data_dir = Path(__file__).resolve().parent / "Data" / "football"
    gml = (data_dir / "football.gml").read_text(encoding="utf-8")
    gml_lines = gml.splitlines()
    if gml_lines and gml_lines[0].startswith("Creator "):
        gml_lines = gml_lines[1:]
    G = nx.parse_gml(gml_lines, label=None)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # 2. Node2Vec configuration
    p = 1.0
    q = 1.0
    embedding_dim = 128
    walks_per_node = 10
    walk_length = 80
    context_size = 5
    num_negative = 5
    lam = 1.5
    lr = 0.0005

    sampler = Node2Vec(
        G, p=p, q=q, dimension=embedding_dim,
        walks_per_node=walks_per_node,
        walk_length=walk_length, context_size=context_size,
        num_communities=G.number_of_nodes(),
    )
    prepared_data = sampler.prepare_data(num_negative=num_negative, device=device)

    custom_results = {}
    for loss_type in ("negative_sampling", "contrastive"):
        # Reset RNGs so both objectives start from the same walks and weights.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f"\nStarting custom training ({loss_type})...")
        emb = sampler.fit(
            num_negative=num_negative,
            epochs=20, lam=lam, beta=0.1, batch_size=256, lr=lr,
            mod_every=5, edge_batch=50_000, warmup_epochs=4,
            loss_type=loss_type, prepared_data=prepared_data, device=device,
        )
        communities = sampler.get_communities()
        groups = defaultdict(set)
        for node, community_id in communities.items():
            groups[community_id].add(node)

        partition = list(groups.values())
        modularity = nx.community.modularity(
            G, partition, weight="weight", resolution=1
        )
        custom_results[loss_type] = (partition, modularity, emb)
        print(f"Embedding shape: {emb.shape}")
        print(f"{loss_type} modularity Q: {modularity:.6f}")

    # Chạy Leiden trên chính graph và chấm điểm bằng cùng hàm modularity.
    leiden_groups = leiden_partition(G, seed=seed)
    leiden_q = nx.community.modularity(
        G, leiden_groups, weight="weight", resolution=1
    )

    node_ids = list(G.nodes())
    kmeans_cluster_count = len(custom_results["negative_sampling"][0])
    kmeans_results = {}
    for loss_type, (_, _, embeddings) in custom_results.items():
        labels = KMeans(
            n_clusters=kmeans_cluster_count,
            random_state=seed,
            n_init=10,
        ).fit_predict(embeddings)
        groups = defaultdict(set)
        for node, label in zip(node_ids, labels):
            groups[int(label)].add(node)
        partition = list(groups.values())
        modularity = nx.community.modularity(
            G, partition, weight="weight", resolution=1
        )
        kmeans_results[loss_type] = (partition, modularity)

    print(
        "\nModularity comparison "
        f"(KMeans K = negative-sampling community count: {kmeans_cluster_count})"
    )
    print(f"{'Method':<34} {'K':>4} {'Q':>12} {'Delta vs Leiden':>18}")
    print("-" * 72)
    for loss_type, (partition, modularity, _) in custom_results.items():
        print(
            f"{'Community head / ' + loss_type:<34} "
            f"{len(partition):>4} {modularity:>12.6f} "
            f"{modularity - leiden_q:>+18.6f}"
        )
        kmeans_partition, kmeans_q = kmeans_results[loss_type]
        print(
            f"{'KMeans / ' + loss_type:<34} "
            f"{len(kmeans_partition):>4} {kmeans_q:>12.6f} "
            f"{kmeans_q - leiden_q:>+18.6f}"
        )
    print(
        f"{'Leiden':<34} {len(leiden_groups):>4} "
        f"{leiden_q:>12.6f} {0.0:>+18.6f}"
    )
if __name__ == "__main__":
    main()
