import random
import networkx as nx
import numpy as np
import torch
from Node2vec_optim import Node2Vec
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
        set_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"
    print(f"Device: {device}")

    data_dir = Path(__file__).resolve().parent / "Data" / "power"
    txt = (data_dir / "power.txt").read_text(encoding="utf-8")
    gml = (data_dir / "power.gml").read_text(encoding="utf-8")

    # The dataset has a metadata line before the actual GML graph.
    gml_lines = gml.splitlines()
    if gml_lines and gml_lines[0].startswith("Creator "):
        gml_lines = gml_lines[1:]
    G = nx.parse_gml(gml_lines, label=None)
    # G= nx.karate_club_graph()  # small graph for testing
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
    freeze_embeddings_after = 5

    custom_results = {}
    for loss_type in ("negative_sampling", "contrastive"):
        # Reset RNGs so both objectives start from the same walks and weights.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        n2v = Node2Vec(
            G, p=p, q=q, dimension=512, walks_per_node=10,
            walk_length=20, context_size=6,
            num_communities=G.number_of_nodes(),
        )
        print(f"\nStarting custom training ({loss_type})...")
        emb = n2v.fit(
            num_negative=num_negative,
            epochs=20, lam=4.0, beta=0.1, batch_size=4096, lr=0.0005,
            mod_every=5, edge_batch=50_000, warmup_epochs=4,
            freeze_embeddings_after=freeze_embeddings_after,
            loss_type=loss_type, device=device,
        )
        communities = n2v.get_communities()
        groups = defaultdict(set)
        for node, community_id in communities.items():
            groups[community_id].add(node)

        partition = list(groups.values())
        modularity = nx.community.modularity(
            G, partition, weight="weight", resolution=1
        )
        custom_results[loss_type] = (partition, modularity)
        print(f"Embedding shape: {emb.shape}")
        print(f"{loss_type} modularity Q: {modularity:.6f}")

    # Chạy Leiden trên chính graph và chấm điểm bằng cùng hàm modularity.
    leiden_groups = leiden_partition(G, seed=seed)
    leiden_q = nx.community.modularity(
        G, leiden_groups, weight="weight", resolution=1
    )

    leiden_sizes = sorted((len(group) for group in leiden_groups), reverse=True)

    print("\nCommunity comparison")
    for loss_type, (partition, modularity) in custom_results.items():
        sizes = sorted((len(group) for group in partition), reverse=True)
        print(f"Custom ({loss_type}): {len(partition)} communities")
        print(f"Custom sizes: {sizes}")
        print(f"Custom modularity Q: {modularity:.6f}")
    print(f"Leiden: {len(leiden_groups)} communities")
    print(f"Leiden sizes: {leiden_sizes}")
    print(f"Leiden modularity Q: {leiden_q:.6f}")
    ns_q = custom_results["negative_sampling"][1]
    contrastive_q = custom_results["contrastive"][1]
    print(f"Delta Q (contrastive - negative_sampling): {contrastive_q - ns_q:+.6f}")
    print(f"Delta Q (negative_sampling - Leiden): {ns_q - leiden_q:+.6f}")
    print(f"Delta Q (contrastive - Leiden): {contrastive_q - leiden_q:+.6f}")
if __name__ == "__main__":
    main()
