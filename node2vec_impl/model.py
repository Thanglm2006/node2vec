import torch

from .data import prepare_node2vec_data
from .skip_gram import CommunityHead, SkipGram
from training.node2vec_trainer import train_node2vec


class Node2Vec:
    def __init__(self, G, p, q, dimension, walks_per_node, walk_length,
                 context_size, num_communities=10):
        self.G = G
        self.p = p
        self.q = q
        self.dimension = dimension
        self.walks_per_node = walks_per_node
        self.walk_length = walk_length
        self.context_size = context_size
        self.num_communities = num_communities
        self.node_ids = list(G.nodes())
        self.node2id = {node: index for index, node in enumerate(self.node_ids)}

        self.model = None
        self.head = None
        self.history = []
        self.prepared_data = None

    def prepare_data(self, num_negative=5, device="cpu"):
        """Generate walks, context pairs, negatives, and graph tensors once."""
        self.prepared_data = prepare_node2vec_data(
            self.G,
            self.node_ids,
            self.node2id,
            p=self.p,
            q=self.q,
            walks_per_node=self.walks_per_node,
            walk_length=self.walk_length,
            context_size=self.context_size,
            num_negative=num_negative,
            device=device,
        )
        return self.prepared_data

    def fit(
        self,
        num_negative=5,
        batch_size=256,
        epochs=5,
        lr=0.001,
        lam=1.0,
        beta=0.1,
        mod_every=20,
        edge_batch=None,
        warmup_epochs=1,
        freeze_embeddings_after=None,
        loss_type="negative_sampling",
        contrastive_temperature=1.0,
        prepared_data=None,
        device=None,
    ):
        """Train on prepared data, preparing it automatically when omitted.

        Pass the result of ``prepare_data`` to reuse walks and samples across
        repeated runs or loss variants.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if prepared_data is None:
            prepared_data = self.prepare_data(num_negative=num_negative, device=device)
        elif tuple(prepared_data.node_ids) != tuple(self.node_ids):
            raise ValueError("prepared_data node order does not match this graph")
        elif prepared_data.num_negative != num_negative:
            raise ValueError("prepared_data was created with a different num_negative")
        else:
            prepared_data = prepared_data.to(device)

        self.prepared_data = prepared_data
        self.model = SkipGram(len(self.node_ids), self.dimension).to(device)
        self.head = CommunityHead(self.dimension, self.num_communities).to(device)
        self.history = train_node2vec(
            self.model,
            self.head,
            prepared_data,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            lam=lam,
            beta=beta,
            mod_every=mod_every,
            edge_batch=edge_batch,
            warmup_epochs=warmup_epochs,
            freeze_embeddings_after=freeze_embeddings_after,
            loss_type=loss_type,
            contrastive_temperature=contrastive_temperature,
            device=device,
        )
        return self.model.get_embeddings().detach().cpu().numpy()

    @torch.no_grad()
    def get_communities(self):
        if self.model is None or self.head is None:
            raise RuntimeError("fit() must be called before get_communities()")
        self.model.eval()
        self.head.eval()
        assignments = self.head(self.model.get_embeddings())
        labels = assignments.argmax(dim=-1).cpu().numpy()
        return {node: int(labels[index]) for index, node in enumerate(self.node_ids)}
