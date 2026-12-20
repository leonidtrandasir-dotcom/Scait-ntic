"""Ранжирование по всему каталогу (без выборки отрицательных примеров)."""
import numpy as np


def top_k(scores, seen, k=10):
    """scores: (пользователи, фильмы). Уже просмотренное не рекомендуется."""
    s = np.array(scores, dtype=np.float32)
    s[seen.nonzero()] = -np.inf
    best = np.argpartition(-s, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, best, 1), axis=1)
    return np.take_along_axis(best, order, 1)


def metrics(recs, target, n_items):
    """HitRate@K, NDCG@K и доля каталога, попавшая хоть в одну рекомендацию."""
    hit = recs == target[:, None]
    gain = hit / np.log2(np.arange(recs.shape[1]) + 2)
    return {"HitRate@10": hit.any(1).mean(), "NDCG@10": gain.sum(1).mean(),
            "Coverage@10": len(np.unique(recs)) / n_items}
