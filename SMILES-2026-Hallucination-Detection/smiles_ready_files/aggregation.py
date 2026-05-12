"""Feature aggregation for SMILES hallucination detection.

The extractor receives hidden states for one sample with shape
(n_layers, seq_len, hidden_dim). The goal is to convert them into one
fixed-size vector for the probe classifier.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _valid_tokens(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return only non-padding token positions and the last real token index."""
    mask = attention_mask.bool()
    if mask.sum() == 0:
        mask = torch.ones_like(attention_mask, dtype=torch.bool)
    last_pos = int(mask.nonzero(as_tuple=False)[-1].item())
    return mask, last_pos


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert hidden states into a single feature vector.

    Final approach:
    - ignore the embedding layer and use the last transformer layers;
    - use mean pooling over real tokens;
    - add the final-token representation from the last layer;
    - add a small representation-drift vector between the last and earlier layers.

    This keeps the solution simple and stable on a small dataset.
    """
    mask, last_pos = _valid_tokens(hidden_states, attention_mask)

    # Do not use the embedding layer. Take the last 6 transformer layers.
    transformer_layers = hidden_states[1:]
    selected = transformer_layers[-6:]  # (6, seq_len, hidden_dim)

    # Mean pooling over real tokens for every selected layer.
    pooled_layers = selected[:, mask, :].mean(dim=1)  # (6, hidden_dim)

    # Last real token from the final layer often contains answer-level information.
    final_last_token = hidden_states[-1, last_pos, :]  # (hidden_dim,)

    # Representation drift: difference between final layer and lower selected layers.
    # This is a compact geometric signal and does not add many features.
    drift = pooled_layers[-1:] - pooled_layers[:-1]
    drift_mean = drift.mean(dim=0)  # (hidden_dim,)

    feature = torch.cat(
        [
            pooled_layers.reshape(-1),
            final_last_token,
            drift_mean,
        ],
        dim=0,
    )
    return feature.float()


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Optional handcrafted features.

    The official solution.py has USE_GEOMETRIC=False by default, but this function
    is implemented so that enabling it still works.
    """
    mask, last_pos = _valid_tokens(hidden_states, attention_mask)
    selected = hidden_states[1:][-6:]
    valid = selected[:, mask, :]

    seq_len = torch.tensor([float(mask.sum().item())], dtype=torch.float32)
    log_seq_len = torch.log1p(seq_len)

    pooled = valid.mean(dim=1)  # (6, hidden_dim)
    layer_norms = pooled.norm(dim=1)  # (6,)

    cos_to_final = []
    for i in range(pooled.shape[0] - 1):
        cos = F.cosine_similarity(pooled[i].unsqueeze(0), pooled[-1].unsqueeze(0)).squeeze(0)
        cos_to_final.append(cos)
    cos_to_final = torch.stack(cos_to_final).float()  # (5,)

    last_token_norm = hidden_states[-1, last_pos, :].norm().reshape(1).float()

    return torch.cat([log_seq_len, layer_norms.float(), cos_to_final, last_token_norm], dim=0)


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    agg_features = aggregate(hidden_states, attention_mask)
    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features], dim=0)
    return agg_features
