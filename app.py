import pickle
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cars import CATEGORIES, FEATURES, NUMERIC, prepare_input

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_model():
    with (ROOT / "car_price.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def training_data():
    raw = pd.read_csv(ROOT / "data/cars_train.csv")
    raw = raw.drop_duplicates(raw.columns.drop("selling_price"))
    return prepare_input(raw).assign(selling_price=raw["selling_price"])


model = load_model()
train = training_data()
st.title("Цена подержанного автомобиля")
forecast, eda, weights = st.tabs(["Прогноз", "Объявления", "Коэффициенты"])

with forecast:
    mode = st.radio("Источник признаков", ["Один автомобиль", "CSV-файл"], horizontal=True)
    if mode == "Один автомобиль":
        with st.form("one_car"):
            left, right = st.columns(2)
            row = {}
            with left:
                row["year"] = st.number_input("Год выпуска", 1900, 2100, 2014)
                row["km_driven"] = st.number_input("Пробег, км", min_value=0, value=70000)
                row["engine"] = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
                row["max_power"] = st.number_input("Мощность, bhp", min_value=0.0, value=81.9)
                row["mileage"] = st.number_input("Пробег на единицу топлива, км/л или км/кг",
                                                 min_value=0.0, value=19.4)
            labels = ["Топливо", "Продавец", "Коробка передач", "Владелец"]
            with right:
                for col, label in zip(CATEGORIES, labels):
                    options = train[col].value_counts().index.tolist()
                    row[col] = st.selectbox(label, options)
                seats = sorted(train["seats"].dropna().astype(int).unique().tolist())
                row["seats"] = st.selectbox("Число мест", seats, index=seats.index(5))
            submit = st.form_submit_button("Рассчитать цену")
        if submit:
            price = model.predict(prepare_input(pd.DataFrame([row])))[0]
            st.metric("Прогноз цены, ₹", f"{price:,.0f}".replace(",", " "))
            if price <= 0:
                st.warning("Модель дала неположительную оценку. Для такого автомобиля прогноз непригоден.")
    else:
        sample = train[FEATURES].head(3).to_csv(index=False).encode("utf-8-sig")
        st.download_button("Скачать пример CSV", sample, "example.csv", "text/csv")
        upload = st.file_uploader("Загрузите CSV в UTF-8 с разделителем-запятой", type="csv")
        if upload is not None:
            try:
                raw = pd.read_csv(upload)
                if raw.empty:
                    raise ValueError("CSV должен содержать хотя бы одно объявление.")
                features = prepare_input(raw)
                unseen = [col for col in CATEGORIES + ["seats"] if
                          (~features[col].dropna().isin(train[col].dropna())).any()]
                if unseen:
                    st.warning("Для новых категорий применяется базовый уровень: " + ", ".join(unseen))
                out = raw.assign(predicted_price=model.predict(features))
                st.dataframe(out, hide_index=True)
                if (out["predicted_price"] <= 0).any():
                    st.warning("В файле есть неположительные прогнозы. Эти оценки непригодны.")
                st.download_button("Скачать прогнозы", out.to_csv(index=False).encode("utf-8-sig"),
                                   "predictions.csv", "text/csv")
            except (ValueError, UnicodeError) as error:
                st.error(str(error))

with eda:
    st.caption(f"Обучающая выборка после удаления повторов: {len(train):,} объявлений.")
    left, right = st.columns(2)
    with left:
        st.subheader("Распределение цен")
        edges = np.geomspace(train.selling_price.min(), train.selling_price.max() + 1, 25)
        counts, _ = np.histogram(train.selling_price, bins=edges)
        bins = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
        chart = alt.Chart(bins).mark_bar().encode(
            x=alt.X("start:Q", bin="binned", scale=alt.Scale(type="log"),
                    title="Цена, ₹ · логарифмическая шкала"),
            x2="end:Q", y=alt.Y("count:Q", title="Объявления"),
            tooltip=[alt.Tooltip("start:Q", title="От", format=",.0f"),
                     alt.Tooltip("end:Q", title="До", format=",.0f"), "count:Q"])
        st.altair_chart(chart, use_container_width=True)
    with right:
        st.subheader("Цена и тип коробки")
        grouped = train.groupby("transmission").selling_price.agg(["median", "size"]).reset_index()
        chart = alt.Chart(grouped).mark_bar().encode(
            x=alt.X("transmission:N", title="Коробка передач"),
            y=alt.Y("median:Q", title="Медианная цена, ₹"), tooltip=["transmission", "median", "size"])
        st.altair_chart(chart, use_container_width=True)

with weights:
    st.subheader("Вклад признаков в прогноз Ridge")
    st.caption("Для числового признака вес показывает сдвиг цены при росте на одно стандартное "
               "отклонение. Для категории — разницу с её базовым уровнем при прочих равных.")
    features = model.named_steps["features"]
    names = features.get_feature_names_out()
    coef = pd.DataFrame({"Признак": names, "Вес": model.named_steps["model"].coef_})
    chart = alt.Chart(coef).mark_bar().encode(
        x=alt.X("Вес:Q", title="Изменение цены, ₹"), y=alt.Y("Признак:N", sort="-x"),
        color=alt.condition(alt.datum["Вес"] >= 0, alt.value("#237065"), alt.value("#b85638")),
        tooltip=["Признак", alt.Tooltip("Вес:Q", format=",.0f")]).properties(height=540)
    st.altair_chart(chart, use_container_width=True)
    cat_encoder = features.named_transformers_["cat"][-1]
    seat_encoder = features.named_transformers_["seats"][-1]
    bases = [str(values[idx]) for values, idx in zip(cat_encoder.categories_, cat_encoder.drop_idx_)]
    bases.append(str(int(seat_encoder.categories_[0][seat_encoder.drop_idx_[0]])))
    st.caption("Базовые уровни: " + ", ".join(f"{key} = {value}"
                                             for key, value in zip(CATEGORIES + ["seats"], bases)))
