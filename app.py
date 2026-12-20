"""Веб-демо: python -m streamlit run app.py"""
import html
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data import Data
from src.models import item_similarity

RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ["HitRate@10", "NDCG@10", "Coverage@10"]
GENRES = {
    "Action": "Боевик", "Adventure": "Приключения", "Animation": "Мультфильм",
    "Children's": "Детский", "Comedy": "Комедия", "Crime": "Криминал",
    "Documentary": "Документальный", "Drama": "Драма", "Fantasy": "Фэнтези",
    "Film-Noir": "Нуар", "Horror": "Ужасы", "Musical": "Мюзикл", "Mystery": "Детектив",
    "Romance": "Мелодрама", "Sci-Fi": "Фантастика", "Thriller": "Триллер",
    "War": "Военный", "Western": "Вестерн",
}

CSS = """
<style>
[data-testid="stToolbar"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], #MainMenu, footer {display: none !important;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; max-width: 1200px;}
.card {display: flex; gap: 14px; align-items: center; padding: 10px 14px; margin-bottom: 8px;
       border-radius: 12px; background: rgba(124,92,255,.09); border: 1px solid rgba(255,255,255,.06);}
.rank {min-width: 30px; height: 30px; border-radius: 50%; background: #7c5cff; color: #fff;
       display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .85rem;}
.dot {min-width: 10px; height: 10px; border-radius: 50%; background: rgba(255,255,255,.28); margin: 0 10px;}
.title {font-weight: 600; font-size: 1rem;}
.year {opacity: .55; font-weight: 400; margin-left: 8px; font-size: .9rem;}
.chip {display: inline-block; padding: 1px 10px; margin: 5px 5px 0 0; border-radius: 999px;
       font-size: .72rem; background: rgba(255,255,255,.09);}
.stats {opacity: .85; margin: .2rem 0 1rem 0;}
</style>
"""


def split_title(raw):
    """'Matrix, The (1999)' -> ('The Matrix', '1999')."""
    m = re.search(r"\s*\((\d{4})\)\s*$", raw)
    year = m.group(1) if m else ""
    base = raw[:m.start()] if m else raw
    art = re.match(r"^(.+?), (The|A|An)( \(.+\))?$", base)
    if art:
        base = f"{art.group(2)} {art.group(1)}{art.group(3) or ''}"
    return base, year


@st.cache_resource(show_spinner="Загрузка данных…")
def load():
    data = Data()
    recs = dict(np.load(RESULTS / "recommendations.npz"))
    summary = pd.read_csv(RESULTS / "summary.csv").set_index("model")
    neighbours = int(re.search(r"\d+", summary.loc["Collaborative Filtering", "setting"]).group())
    meta = [(*split_title(t), [GENRES.get(g, g) for g in gs.split("|")])
            for t, gs in zip(data.movies.title, data.movies.genres)]
    return data, recs, summary, item_similarity(data.R, neighbours=neighbours), meta


def cards(ids, meta, ranked):
    rows = []
    for n, i in enumerate(ids, 1):
        title, year, genres = meta[i]
        chips = "".join(f'<span class="chip">{g}</span>' for g in genres)
        badge = f'<div class="rank">{n}</div>' if ranked else '<div class="dot"></div>'
        rows.append(f'<div class="card">{badge}<div><div class="title">{html.escape(title)}'
                    f'<span class="year">{year}</span></div>{chips}</div></div>')
    return "".join(rows)


st.set_page_config(page_title="Рекомендательная система фильмов", page_icon="🎬", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
data, recs, summary, sim, meta = load()

st.title(" Рекомендательная система фильмов")

tab_user, tab_pick, tab_compare = st.tabs(
    ["Пользователь из набора", "Подобор фильмов", "Сравнение моделей"])

with tab_user:
    st.session_state.setdefault("user", 1)

    def random_user():
        st.session_state.user = random.randint(1, data.n_users)

    c1, c2, c3 = st.columns([1.2, 1, 3.5], vertical_alignment="bottom")
    with c1:
        number = st.number_input("Номер пользователя", 1, data.n_users, key="user")
    with c2:
        st.button("🎲 Случайный", on_click=random_user, width="stretch")
    with c3:
        model = st.radio("Модель", list(recs), horizontal=True)

    user = int(number) - 1
    watched = data.train[data.train.u == user].i.to_numpy()
    top = Counter(g for i in watched for g in meta[i][2]).most_common(3)
    favourite = ", ".join(g for g, _ in top)
    st.markdown(f'<div class="stats">Просмотрено фильмов: <b>{len(watched)}</b>. '
                f'Чаще всего: <b>{favourite}</b>.</div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Что смотрел (последние 10)")
        st.markdown(cards(watched[-10:][::-1], meta, ranked=False), unsafe_allow_html=True)
    with right:
        st.subheader(f"Что советует: {model}")
        st.markdown(cards(recs[model][user], meta, ranked=True), unsafe_allow_html=True)

with tab_pick:
    st.write("Выберите несколько любимых фильмов. Рекомендации считает Collaborative Filtering.")
    liked = st.multiselect("Любимые фильмы", range(data.n_items),
                           format_func=lambda i: f"{meta[i][0]} ({meta[i][1]})",
                           placeholder="Начните вводить название…")
    if liked:
        score = sim[:, liked].sum(1)
        score[liked] = -np.inf
        best = np.argsort(-score)[:10]
        best = best[score[best] > 0]
        st.subheader("Вам может понравиться")
        st.markdown(cards(best, meta, ranked=True), unsafe_allow_html=True)
    else:
        st.info("Выберите хотя бы один фильм, и здесь появятся рекомендации.")

with tab_compare:
    st.subheader("Результаты на тесте")
    table = summary[METRICS + ["setting"]].rename(columns={"setting": "Настройка"})
    table.index.name = "Модель"
    st.dataframe(table.style.format({m: "{:.3f}" for m in METRICS})
                 .highlight_max(subset=METRICS, color="#4a3aa8"), width="stretch")
    cols = st.columns(3)
    for col, metric in zip(cols, METRICS):
        with col:
            st.markdown(f"**{metric}**")
            st.bar_chart(summary[metric], height=260, horizontal=True, color="#7c5cff")
