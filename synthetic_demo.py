"""Reproducible classroom simulation built entirely from fictional inputs."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
PROFILE_COUNT = 800
REGULARITY = "Régularité des paiements"
STABILITY = "Stabilité simulée"
INCIDENTS = "Incidents fictifs"
HISTORY = "Durée du suivi"
DURATIONS = ("Courte", "Moyenne", "Longue")
NUMERIC = [REGULARITY, STABILITY, INCIDENTS]
CLASSES = ("Profil A", "Profil B")


def build_training_sample():
    """Draw independent inputs, then assign labels with a fictional rule and noise."""
    rng = np.random.default_rng(SEED)
    sample = pd.DataFrame({
        REGULARITY: rng.integers(0, 11, PROFILE_COUNT),
        STABILITY: rng.integers(0, 11, PROFILE_COUNT),
        INCIDENTS: rng.integers(0, 6, PROFILE_COUNT),
        HISTORY: rng.choice(DURATIONS, PROFILE_COUNT),
    })
    duration_bonus = sample[HISTORY].map(dict(zip(DURATIONS, (0.0, 0.3, 0.6))))
    signal = (
        0.65 * sample[REGULARITY] + 0.35 * sample[STABILITY] - 0.9 * sample[INCIDENTS]
        + duration_bonus + rng.normal(0, 1.15, PROFILE_COUNT)
    )
    labels = np.where(signal >= 3, CLASSES[0], CLASSES[1])
    return sample, labels


def train_demo():
    """Fit the same two educational model families on generated profiles."""
    sample, labels = build_training_sample()
    estimators = {
        "Régression logistique": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    models = {}
    for name, estimator in estimators.items():
        prep = ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), [HISTORY]),
        ])
        model = Pipeline([("prepare", prep), ("model", estimator)])
        models[name] = model.fit(sample, labels)
    return models


def predict_profile(model, profile):
    """Associate each probability with its model's own class label."""
    profile = pd.DataFrame([profile])
    probabilities = model.predict_proba(profile)[0]
    return str(model.predict(profile)[0]), dict(zip(model.classes_, probabilities))
