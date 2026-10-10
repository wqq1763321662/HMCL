"""Spectral initialization for learnable assignments."""

import warnings
import numpy as np
import torch


def formal_spectral_discrete_logits(affinity, num_clusters, seed, *, node_features=None, scale=4.0, noise=0.01):
    value = torch.as_tensor(affinity, dtype=torch.float32, device="cpu")
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("affinity must have shape [node,node]")
    nodes = int(value.shape[0])
    clusters = int(num_clusters)
    if not 1 <= clusters <= nodes:
        raise ValueError("num_clusters must be in [1, node_count]")
    if not torch.isfinite(value).all():
        raise ValueError("affinity must be finite")
    if float(scale) <= 0.0 or float(noise) < 0.0:
        raise ValueError("scale must be positive and noise must be nonnegative")
    weights = value.numpy().astype(np.float32, copy=False)
    weights = np.maximum((weights + weights.T) * 0.5, 0.0)
    from sklearn.cluster import KMeans, SpectralClustering

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak")
        warnings.filterwarnings("ignore", message="Graph is not fully connected")
        warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
        if float(weights.sum()) > 1e-08:
            labels = SpectralClustering(
                n_clusters=clusters, affinity="precomputed", assign_labels="kmeans", random_state=int(seed), n_init=20
            ).fit_predict(weights)
        else:
            if node_features is None:
                raise ValueError("node_features are required when spectral affinity has no mass")
            features = np.asarray(torch.as_tensor(node_features, dtype=torch.float32, device="cpu"))
            if features.ndim != 2 or features.shape[0] != nodes:
                raise ValueError("node_features must have shape [node,feature]")
            if not np.isfinite(features).all():
                raise ValueError("node_features must be finite")
            mean = features.mean(axis=0, keepdims=True)
            std = features.std(axis=0, keepdims=True)
            normalized = (features - mean) / np.maximum(std, 1e-08)
            labels = KMeans(n_clusters=clusters, init="k-means++", n_init=20, random_state=int(seed)).fit_predict(
                normalized
            )
    one_hot = np.eye(clusters, dtype=np.float32)[np.asarray(labels, dtype=np.int64)]
    jitter = np.random.default_rng(int(seed)).normal(size=(nodes, clusters)).astype(np.float32)
    logits = one_hot * float(scale) + float(noise) * jitter
    return torch.from_numpy(logits.astype(np.float32, copy=False))


def release_variant_spectral_logits(affinity, num_clusters, seed, *, scale=4.0, noise=0.01):
    value = torch.as_tensor(affinity, dtype=torch.float32, device="cpu")
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("affinity must have shape [node,node]")
    nodes = int(value.shape[0])
    if not 1 <= int(num_clusters) <= nodes:
        raise ValueError("num_clusters must be in [1, node_count]")
    if not torch.isfinite(value).all():
        raise ValueError("affinity must be finite")
    if float(scale) <= 0.0 or float(noise) < 0.0:
        raise ValueError("scale must be positive and noise must be nonnegative")
    symmetric = ((value + value.T) * 0.5).clamp_min(0.0)
    symmetric.fill_diagonal_(0.0)
    degree = symmetric.sum(dim=1).clamp_min(1e-08)
    inv_sqrt = degree.rsqrt()
    normalized = inv_sqrt[:, None] * symmetric * inv_sqrt[None, :]
    _, eigenvectors = torch.linalg.eigh(normalized)
    embedding = eigenvectors[:, -int(num_clusters) :].clone()
    for column in range(embedding.shape[1]):
        pivot = int(torch.argmax(embedding[:, column].abs()))
        sign = torch.sign(embedding[pivot, column])
        embedding[:, column] *= 1.0 if float(sign) >= 0.0 else -1.0
    embedding = embedding / embedding.norm(dim=1, keepdim=True).clamp_min(1e-08)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    jitter = torch.randn(embedding.shape, generator=generator, dtype=embedding.dtype)
    return (float(scale) * embedding + float(noise) * jitter).to(torch.float32)
