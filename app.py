"""Public portfolio preview of the Scoring Crédit learning project."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from synthetic_demo import (
    CLASSES, DURATIONS, HISTORY, INCIDENTS, PROFILE_COUNT, REGULARITY, STABILITY,
    predict_profile, train_demo,
)


st.set_page_config(page_title="Scoring Crédit · Projet d’apprentissage", layout="wide")


@st.cache_resource
def load_demo_models():
    return train_demo()


def french_percent(value):
    return f"{value:.1%}".replace(".", ",").replace("%", " %")


def french_decimal(value):
    return f"{value:.3f}".replace(".", ",")


@st.cache_data
def load_study_summary():
    path = Path(__file__).with_name("study_summary.json")
    return json.loads(path.read_text(encoding="utf-8"))


st.title("Scoring Crédit")
st.write("Projet d’apprentissage de Rafika Cervera")
st.caption("Comparaison de deux modèles de classification et mise en situation sur des profils fictifs.")
overview, simulation = st.tabs(["Résultats de l’étude", "Démo sur profils fictifs"])

with overview:
    report = load_study_summary()
    dataset, protocol = report["dataset"], report["protocol"]
    st.subheader("Étude initiale et évaluation révisée")
    st.write("L’étude initiale a été réalisée sur un jeu de données fictif.")
    cols = st.columns(3)
    cols[0].metric("Observations étudiées", dataset["observations"])
    cols[1].metric("Identifiants distincts", dataset["unique_identifiers"])
    cols[2].metric("Observations de test", protocol["test_observations"])
    st.write(
        f"Les modèles ont été entraînés sur {protocol['training_observations']} observations. "
        "Un même identifiant reste dans un seul ensemble au moment du découpage. "
        "La validation croisée est effectuée sur l’apprentissage."
    )
    metrics = pd.DataFrame.from_dict(report["models"], orient="index")
    indicators = pd.DataFrame({
        "Exactitude": metrics["accuracy"].map(french_percent),
        "AUC ROC": metrics["auc_bad_class"].map(french_decimal),
        "F1 macro": metrics["f1_macro"].map(french_decimal),
    })
    st.dataframe(indicators, width="stretch")
    st.caption(
        "Les résultats se rapportent aux observations de test de l’étude et à la classe positive "
        f"« {protocol['auc_positive_label']} » pour l’AUC. "
        "La méthode de calcul des deux scores du jeu d’étude reste à documenter."
    )
    st.bar_chart(pd.Series(dataset["class_counts"], name="Observations"), height=220)
    st.caption("Répartition des classes telles qu’elles figurent dans l’étude.")

with simulation:
    st.subheader("Comparer les prédictions sur un profil fictif")
    st.info(
        f"Les deux modèles de cette démo sont entraînés sur {PROFILE_COUNT} profils générés "
        "par une règle fictive, indépendamment de l’étude initiale. La simulation a une visée pédagogique."
    )
    with st.form("simulation"):
        first, second = st.columns(2)
        regularity = first.slider(REGULARITY, 0, 10, 5)
        stability = second.slider(STABILITY, 0, 10, 5)
        incidents = first.slider(INCIDENTS, 0, 5, 1)
        duration = second.selectbox(HISTORY, DURATIONS, index=1)
        submitted = st.form_submit_button("Comparer les modèles", type="primary")
    if submitted:
        profile = {REGULARITY: regularity, STABILITY: stability, INCIDENTS: incidents, HISTORY: duration}
        for col, (name, model) in zip(st.columns(2), load_demo_models().items()):
            label, probabilities = predict_profile(model, profile)
            col.markdown(f"**{name}**")
            col.metric("Classe fictive prédite", label)
            for class_name in CLASSES:
                col.metric(f"Probabilité estimée · {class_name}", french_percent(probabilities[class_name]))
        st.caption("Les probabilités décrivent les deux classes fictives de la simulation.")
