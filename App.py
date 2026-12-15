"""
Application Streamlit - Prédiction de la souscription à un dépôt à terme (Bank Marketing)
Fichiers nécessaires dans le même dossier que app.py :
    encoders.joblib, uniques.joblib, scaler.joblib, rf_model.joblib
"""
from pathlib import Path

import joblib as jb
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# Configuration de la page
# ------------------------------------------------------------------
st.set_page_config(page_title="Prédiction souscription bancaire", page_icon="🏦", layout="wide")

BASE_DIR = Path(__file__).parent
CLASSNAMES = ["Pas de Dépôt", "Dépôt"]

# Colonnes utilisées à l'entraînement (repli si le scaler ne les mémorise pas)
FEATURE_COLS_DEFAUT = ["age", "job", "marital", "education", "default", "housing",
                       "loan", "contact", "month", "day_of_week", "poutcome"]

# Valeurs par défaut des variables numériques
VALEURS_NUM = {"age": 40, "duration": 200, "campaign": 1, "pdays": 999, "previous": 0}


# ------------------------------------------------------------------
# Chargement des objets (une seule fois grâce au cache)
# ------------------------------------------------------------------
@st.cache_resource
def charger_objets():
    encoders = jb.load(BASE_DIR / "encoders.joblib")
    uniques = jb.load(BASE_DIR / "uniques.joblib")
    scaler = jb.load(BASE_DIR / "scaler.joblib")
    rf = jb.load(BASE_DIR / "rf_model.joblib")
    return encoders, uniques, scaler, rf


try:
    encoders, uniques, scaler, rf = charger_objets()
except FileNotFoundError as e:
    st.error(f"Fichier manquant : {e.filename}. Placez les fichiers .joblib à côté de app.py.")
    st.stop()

# Les colonnes exactes vues par le scaler à l'entraînement (plus sûr que de les recopier)
if hasattr(scaler, "feature_names_in_"):
    FEATURE_COLS = list(scaler.feature_names_in_)
else:
    FEATURE_COLS = FEATURE_COLS_DEFAUT

CAT_COLS = [c for c in FEATURE_COLS if c in uniques]
NUM_COLS = [c for c in FEATURE_COLS if c not in uniques]


# ------------------------------------------------------------------
# Tables d'encodage par colonne
# - si encoders.joblib est un dict {colonne: LabelEncoder} -> on l'utilise
# - sinon (un seul LabelEncoder sauvegardé) -> on reconstruit l'encodage
#   à partir des valeurs uniques : LabelEncoder trie les classes par ordre
#   alphabétique et leur attribue 0, 1, 2... On reproduit exactement cela.
# ------------------------------------------------------------------
def construire_mappings():
    mappings, sources = {}, {}
    for col in CAT_COLS:
        valeurs_uniques = sorted({str(v).strip() for v in uniques[col]})
        enc = encoders.get(col) if isinstance(encoders, dict) else None
        classes_enc = [str(c).strip() for c in getattr(enc, "classes_", [])]
        # On n'utilise l'encodeur sauvegardé que s'il connaît bien toutes les
        # valeurs de la colonne (sinon il a été ajusté sur une autre colonne).
        if classes_enc and set(valeurs_uniques) <= set(classes_enc):
            classes, sources[col] = classes_enc, "encodeur sauvegardé"
        else:
            classes, sources[col] = valeurs_uniques, "reconstruit depuis uniques (ordre alphabétique)"
        mappings[col] = {val: i for i, val in enumerate(classes)}
    return mappings, sources


MAPPINGS, SOURCES = construire_mappings()

with st.sidebar.expander("🔧 Diagnostic"):
    st.write("Type de encoders.joblib :", type(encoders).__name__)
    if isinstance(encoders, dict):
        st.write("Clés :", list(encoders.keys()))
    st.write("Colonnes attendues par le modèle :", FEATURE_COLS)
    for col in CAT_COLS:
        st.write(f"**{col}** — {SOURCES[col]}")
        st.caption(str(MAPPINGS[col]))


# ------------------------------------------------------------------
# Fonctions de préparation et de prédiction
# ------------------------------------------------------------------
def preparer(x_new: pd.DataFrame) -> pd.DataFrame:
    """Encode + normalise un DataFrame brut, comme à l'entraînement."""
    manquantes = [c for c in FEATURE_COLS if c not in x_new.columns]
    if manquantes:
        raise ValueError(f"Colonnes manquantes : {', '.join(manquantes)}")
    x_new = x_new[FEATURE_COLS].copy()
    for col in CAT_COLS:
        valeurs = x_new[col].astype(str).str.strip()
        inconnues = set(valeurs) - set(MAPPINGS[col])
        if inconnues:
            raise ValueError(f"Valeur(s) inconnue(s) dans « {col} » : {', '.join(sorted(inconnues))}")
        x_new[col] = valeurs.map(MAPPINGS[col])
    return pd.DataFrame(scaler.transform(x_new), columns=FEATURE_COLS)


def libelle(pred) -> str:
    """Transforme la sortie du modèle (0/1 ou 'no'/'yes') en texte lisible."""
    if str(pred).lower() in ("1", "yes", "oui", "true"):
        return CLASSNAMES[1]
    return CLASSNAMES[0]


def probabilite_depot(x_prep: pd.DataFrame):
    """Probabilité de la classe 'Dépôt', si le modèle la fournit."""
    if not hasattr(rf, "predict_proba"):
        return None
    proba = rf.predict_proba(x_prep)
    classes = [str(c).lower() for c in rf.classes_]
    idx = next((i for i, c in enumerate(classes) if c in ("1", "yes", "true")), len(classes) - 1)
    return proba[:, idx]


# ------------------------------------------------------------------
# Interface
# ------------------------------------------------------------------
st.title("🏦 Prédiction de la souscription bancaire")
st.write(
    "Ce modèle de Machine Learning (Random Forest) prédit si un client souscrira ou non "
    "à un dépôt à terme à partir de son profil (âge, profession, situation matrimoniale, "
    "niveau d'études, prêts) et des informations sur les contacts et campagnes précédentes."
)

onglet1, onglet2 = st.tabs(["Prédiction simple", "Prédiction multiple (CSV)"])

# ---------------- Onglet 1 : un seul client ----------------
with onglet1:
    st.subheader("Prédire pour un client")
    with st.form("form_simple"):
        saisies = {}
        cols = st.columns(3)
        for i, col in enumerate(FEATURE_COLS):
            with cols[i % 3]:
                if col in CAT_COLS:
                    options = list(uniques[col])
                    saisies[col] = st.selectbox(col, options, index=0)
                else:
                    saisies[col] = st.number_input(col, value=VALEURS_NUM.get(col, 0), step=1)
        valider = st.form_submit_button("Prédire", type="primary")

    if valider:
        try:
            x_prep = preparer(pd.DataFrame([saisies]))
            resultat = libelle(rf.predict(x_prep)[0])
            proba = probabilite_depot(x_prep)
            if resultat == CLASSNAMES[1]:
                st.success(f"Résultat de la souscription : **{resultat}**")
            else:
                st.warning(f"Résultat de la souscription : **{resultat}**")
            if proba is not None:
                st.metric("Probabilité de souscription", f"{proba[0]:.1%}")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {e}")

# ---------------- Onglet 2 : fichier CSV ----------------
with onglet2:
    st.subheader("Prédire pour plusieurs clients")
    st.write("Le fichier CSV doit contenir les colonnes : " + ", ".join(f"`{c}`" for c in FEATURE_COLS))

    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])
    if fichier is not None:
        try:
            df_input = pd.read_csv(fichier, sep=None, engine="python")  # détecte , ou ;
            st.write(f"{len(df_input)} lignes chargées. Aperçu :")
            st.dataframe(df_input.head(), use_container_width=True)

            x_prep = preparer(df_input)
            df_input["prediction"] = [libelle(p) for p in rf.predict(x_prep)]
            proba = probabilite_depot(x_prep)
            if proba is not None:
                df_input["proba_depot"] = proba.round(3)

            st.success("Prédictions terminées.")
            st.dataframe(df_input, use_container_width=True)
            st.bar_chart(df_input["prediction"].value_counts())

            st.download_button(
                "Télécharger le CSV avec les prédictions",
                data=df_input.to_csv(index=False).encode("utf-8"),
                file_name="predictions_avec_resultats.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Erreur : {e}")