"""MovieLens 1M: загрузка и разбиение по времени (leave-one-out)."""
import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DIR = Path(__file__).resolve().parent.parent / "data" / "ml-1m"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def download():
    if (DIR / "ratings.dat").exists() and (DIR / "movies.dat").exists():
        return
    print("Скачиваю MovieLens 1M (около 6 МБ)...")
    DIR.mkdir(parents=True, exist_ok=True)
    try:                                  # сертификаты certifi лечат ошибку SSL на Windows
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(URL, timeout=120, context=context) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    except OSError as err:
        raise FileNotFoundError(
            f"Не удалось скачать данные ({err}).\n"
            f"Скачайте вручную {URL}, распакуйте и положите ratings.dat и movies.dat "
            f"в папку {DIR}") from None
    for name in ("ratings.dat", "movies.dat"):
        (DIR / name).write_bytes(archive.read(f"ml-1m/{name}"))


class Data:
    """Каждая оценка считается фактом просмотра. У каждого пользователя последний
    фильм идёт в тест, предпоследний — в валидацию, остальные — в обучение."""

    def __init__(self):
        download()
        r = pd.read_csv(DIR / "ratings.dat", sep="::", engine="python",
                        names=["user", "movie", "rating", "time"])
        m = pd.read_csv(DIR / "movies.dat", sep="::", engine="python",
                        names=["movie", "title", "genres"], encoding="latin-1")
        r["u"] = r.user.astype("category").cat.codes
        items = r.movie.astype("category")
        r["i"] = items.cat.codes
        self.movies = m.set_index("movie").loc[items.cat.categories].reset_index()
        r = r.sort_values(["u", "time"], kind="stable")
        rank_from_end = r.groupby("u").cumcount(ascending=False)
        self.train = r[rank_from_end >= 2]
        self.val = r[rank_from_end == 1].i.to_numpy()    # по одному фильму на пользователя
        self.test = r[rank_from_end == 0].i.to_numpy()
        self.n_users, self.n_items = r.u.nunique(), r.i.nunique()
        self.R = sparse.csr_matrix(
            (np.ones(len(self.train), np.float32), (self.train.u, self.train.i)),
            shape=(self.n_users, self.n_items))
