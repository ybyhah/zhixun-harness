"""Small, clipped sensor interactions learned in the current authorized run."""
import numpy as np

MAX_PAIRS = 72


def design(x, pairs):
    clipped = np.clip(x, -3.0, 3.0)
    return clipped[:, pairs[:, 0]] * clipped[:, pairs[:, 1]]


def select_pairs(x, residual, existing):
    if len(x) < 48 or x.shape[1] < 2 or len(existing) >= MAX_PAIRS:
        return list(existing)
    indices = np.linspace(0, len(x) - 1, min(1536, len(x)), dtype=int)
    block = np.clip(x[indices], -3.0, 3.0)
    error = residual[indices].copy()
    error -= error.mean()
    block -= block.mean(axis=0)
    energy = np.linalg.norm(block, axis=0) + 1e-7
    square = block ** 2
    square -= square.mean(axis=0)
    strength = np.maximum(np.abs(block.T @ error) / energy,
                          np.abs(square.T @ error) / (np.linalg.norm(square, axis=0) + 1e-7))
    top = np.argsort(-strength, kind="stable")[:min(12, len(strength))]
    terms = np.asarray(sorted({(min(i, j), max(i, j)) for i in top for j in top}), dtype=int)
    basis = design(x[indices], terms)
    basis -= basis.mean(axis=0)
    utility = np.abs(basis.T @ error) / (np.linalg.norm(basis, axis=0) + 1e-7)
    found = set(existing)
    priorities = []
    for idx in np.argsort(-utility, kind="stable"):
        pair = (int(terms[idx, 0]), int(terms[idx, 1]))
        if pair not in found:
            priorities.append(pair)
        if len(priorities) >= min(20, MAX_PAIRS - len(existing)):
            break
    return sorted([*existing, *priorities])
