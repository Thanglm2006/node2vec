import torch
from tqdm import tqdm

from node2vec_impl.skip_gram import (
    ContrastiveLoss,
    NegativeSamplingLoss,
    collapse_regularization,
    soft_modularity,
)


def train_node2vec(model, head, data, *, epochs, batch_size, lr, lam, beta,
                   mod_every, edge_batch, warmup_epochs,
                   freeze_embeddings_after, loss_type,
                   contrastive_temperature, device):
    if loss_type == "negative_sampling":
        criterion = NegativeSamplingLoss()
    elif loss_type == "contrastive":
        criterion = ContrastiveLoss(temperature=contrastive_temperature)
    else:
        raise ValueError("loss_type must be 'negative_sampling' or 'contrastive'")

    sources = data.sources
    positive_contexts = data.positive_contexts
    negatives = data.negatives
    src, dst = data.graph_src, data.graph_dst
    edge_weight, degree = data.edge_weight, data.degree
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()), lr=lr
    )
    num_pairs = sources.size(0)
    num_edges = src.numel()
    history = []
    embeddings_frozen = False

    for epoch in range(epochs):
        if (
            freeze_embeddings_after is not None
            and not embeddings_frozen
            and epoch >= freeze_embeddings_after
        ):
            model.source_embedding.weight.requires_grad_(False)
            model.context_embedding.weight.requires_grad_(False)
            embeddings_frozen = True

        model.train()
        head.train()
        use_modularity = epoch >= warmup_epochs and lam > 0
        permutation = torch.randperm(num_pairs, device=device)
        total_loss, total_samples = 0.0, 0
        last_q = float("nan")

        progress = tqdm(
            range(0, num_pairs, batch_size),
            desc=f"Epoch [{epoch + 1}/{epochs}]",
        )
        for step, start in enumerate(progress):
            indices = permutation[start:start + batch_size]
            source = sources[indices]
            positive = positive_contexts[indices]
            negative = negatives[indices]

            if embeddings_frozen:
                with torch.no_grad():
                    skipgram_loss = criterion(
                        model(source, positive),
                        model(source.unsqueeze(1), negative),
                    )
                loss = None
            else:
                skipgram_loss = criterion(
                    model(source, positive),
                    model(source.unsqueeze(1), negative),
                )
                loss = skipgram_loss

            if use_modularity and step % mod_every == 0:
                assignments = head(model.get_embeddings())
                edge_idx = None
                if edge_batch is not None and edge_batch < num_edges:
                    edge_idx = torch.randint(
                        num_edges, (edge_batch,), device=device
                    )
                q = soft_modularity(
                    assignments, src, dst, edge_weight, degree, edge_idx
                )
                community_loss = -lam * q + beta * collapse_regularization(
                    assignments
                )
                loss = community_loss if loss is None else loss + community_loss
                last_q = q.item()

            if loss is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            batch_count = source.size(0)
            total_loss += skipgram_loss.item() * batch_count
            total_samples += batch_count
            progress.set_postfix(ns=f"{skipgram_loss.item():.4f}", Q=f"{last_q:.4f}")

        history.append(
            {
                "skipgram_loss": total_loss / total_samples,
                "modularity": last_q,
            }
        )
        print(
            f"Epoch [{epoch + 1}/{epochs}] {loss_type} loss: "
            f"{history[-1]['skipgram_loss']:.4f} | Q_soft: {last_q:.4f}"
        )

    return history
