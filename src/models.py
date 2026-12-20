"""Четыре модели. Каждая возвращает матрицу оценок (пользователи x фильмы)."""
import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd
from torch import nn


def item_similarity(R, neighbours=100):
    """Косинусная близость фильмов по тому, кто их смотрел."""
    co = (R.T @ R).toarray()
    norm = np.sqrt(np.diag(co))
    norm[norm == 0] = 1
    sim = co / np.outer(norm, norm)
    np.fill_diagonal(sim, 0)
    weakest = np.argsort(-sim, axis=1)[:, neighbours:]
    np.put_along_axis(sim, weakest, 0, axis=1)
    return sim.astype(np.float32)


def collaborative(data, neighbours=100):
    return np.asarray(data.R @ item_similarity(data.R, neighbours).T)


def svd(data, rank=32):
    U, s, Vt = randomized_svd(data.R, rank, random_state=0)
    return (U * s) @ Vt


class NeuMF(nn.Module):
    """Neural Collaborative Filtering: матричная факторизация + MLP."""

    def __init__(self, n_users, n_items, d=32):
        super().__init__()
        self.ug, self.ig = nn.Embedding(n_users, d), nn.Embedding(n_items, d)
        self.um, self.im = nn.Embedding(n_users, d), nn.Embedding(n_items, d)
        for e in (self.ug, self.ig, self.um, self.im):
            nn.init.normal_(e.weight, std=0.01)
        self.mlp = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.out = nn.Linear(d + 32, 1)

    def forward(self, u, i):
        gmf = self.ug(u) * self.ig(i)
        deep = self.mlp(torch.cat([self.um(u), self.im(i)], -1))
        return self.out(torch.cat([gmf, deep], -1)).squeeze(-1)


def neumf(data, on_epoch, epochs=20, negatives=4):
    torch.manual_seed(0)
    model = NeuMF(data.n_users, data.n_items)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    u = torch.tensor(data.train.u.to_numpy(), dtype=torch.long)
    i = torch.tensor(data.train.i.to_numpy(), dtype=torch.long)
    for epoch in range(1, epochs + 1):
        model.train()
        # на каждый просмотр — несколько случайных «непросмотренных» фильмов
        users = u.repeat(negatives + 1)
        items = torch.cat([i, torch.randint(data.n_items, (len(i) * negatives,))])
        label = torch.cat([torch.ones(len(i)), torch.zeros(len(i) * negatives)])
        for b in torch.randperm(len(users)).split(4096):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(users[b], items[b]), label[b])
            loss.backward()
            opt.step()

        def scores():
            model.eval()
            every = torch.arange(data.n_items)
            with torch.no_grad():
                return np.stack([model(torch.full_like(every, x), every).numpy()
                                 for x in range(data.n_users)])
        if on_epoch(epoch, scores):
            break


def lightgcn(data, on_epoch, epochs=60, d=64, layers=3):
    """LightGCN: эмбеддинги распространяются по графу «пользователь — фильм»."""
    torch.manual_seed(0)
    nu, ni = data.n_users, data.n_items
    u = torch.tensor(data.train.u.to_numpy(), dtype=torch.long)
    i = torch.tensor(data.train.i.to_numpy(), dtype=torch.long)
    row = torch.cat([u, i + nu])
    col = torch.cat([i + nu, u])
    degree = torch.bincount(row, minlength=nu + ni).clamp(min=1).float()
    weight = (degree[row] * degree[col]).pow(-0.5)
    graph = torch.sparse_coo_tensor(torch.stack([row, col]), weight,
                                    (nu + ni, nu + ni)).coalesce().to_sparse_csr()
    emb = nn.Parameter(torch.randn(nu + ni, d) * 0.1)
    opt = torch.optim.Adam([emb], lr=5e-3)

    def propagate():
        layer, total = emb, emb
        for _ in range(layers):
            layer = torch.sparse.mm(graph, layer)
            total = total + layer
        return total / (layers + 1)

    for epoch in range(1, epochs + 1):
        for b in torch.randperm(len(u)).split(8192):
            neg = torch.randint(ni, (len(b),))
            z = propagate()
            zu = z[u[b]]
            diff = (zu * z[nu + i[b]]).sum(1) - (zu * z[nu + neg]).sum(1)
            reg = (emb[u[b]].pow(2).sum() + emb[nu + i[b]].pow(2).sum()
                   + emb[nu + neg].pow(2).sum()) / len(b)
            loss = -nn.functional.logsigmoid(diff).mean() + 1e-4 * reg   # BPR
            opt.zero_grad()
            loss.backward()
            opt.step()

        def scores():
            with torch.no_grad():
                z = propagate()
                return (z[:nu] @ z[nu:].T).numpy()
        if on_epoch(epoch, scores):
            break
