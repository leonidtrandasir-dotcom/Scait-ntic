"""Обучение всех моделей и сравнение. Настройки выбираются по валидации,
итоговые цифры считаются на тесте."""
import time

import numpy as np
import pandas as pd
from scipy import sparse

from src import models
from src.data import Data
from src.evaluate import metrics, top_k


def main():
    data = Data()
    users = np.arange(data.n_users)
    seen_test = data.R + sparse.csr_matrix((np.ones(data.n_users), (users, data.val)), data.R.shape)
    rows, recs = [], {}

    def val_ndcg(scores):
        return metrics(top_k(scores, data.R), data.val, data.n_items)["NDCG@10"]

    def report(name, scores, setting, started):
        top = top_k(scores, seen_test, 10)
        recs[name] = top
        rows.append({"model": name, **metrics(top, data.test, data.n_items),
                     "setting": setting, "min": (time.time() - started) / 60})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).round(4).to_csv("results/summary.csv", index=False)
        np.savez_compressed("results/recommendations.npz", **recs)

    for name, fn, key, grid in [("Collaborative Filtering", models.collaborative, "neighbours", [5, 10, 20, 50, 100, 200]),
                                ("SVD", models.svd, "rank", [8, 16, 32, 64, 128, 256])]:
        t = time.time()
        best = max(grid, key=lambda v: val_ndcg(fn(data, v)))
        report(name, fn(data, best), f"{key}={best}", t)

    for name, fn, every, patience in [("Neural (NeuMF)", models.neumf, 2, 2),
                                      ("Graph (LightGCN)", models.lightgcn, 5, 2)]:
        t = time.time()
        best = {"ndcg": -1, "bad": 0}

        def on_epoch(epoch, scores):
            if epoch % every:
                return False
            s = scores()
            v = val_ndcg(s)
            print(f"{name}: эпоха {epoch}, val NDCG@10 = {v:.4f}", flush=True)
            if v > best["ndcg"]:
                best.update(ndcg=v, epoch=epoch, scores=s, bad=0)
            else:
                best["bad"] += 1
            return best["bad"] >= patience

        fn(data, on_epoch)
        report(name, best["scores"], f"epoch={best['epoch']}", t)

    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
