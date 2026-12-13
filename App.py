import pandas as pd
import joblib as jb
import streamlit as st

st.set_page_config(page_title="Prédiction de souscription bancaire", page_icon="🏦", layout="wide")


# ---------- Chargement des objets (une seule fois grâce au cache) ----------
@st.cache_resource
def charger_objets():
    encoders = jb.load("encoders.joblib")
    uniques = jb.load("uniques.joblib")
    scaler = jb.load("scaler.joblib")
    rf = jb.load("rf_model.joblib")
    return encoders, uniques, scaler, rf


encoders, uniques, scaler, rf = charger_objets()

classnames = ["Pas de Dépôt", "Dépôt"]
# Colonnes utilisées par le modèle (les mêmes qu'à l'entraînement)
feature_cols = ["age", "job", "marital", "education", "default", "housing",
                "loan", "contact", "month", "day_of_week", "poutcome"]
cat_cols = [c for c in feature_cols if c in uniques]


def preparer(x_new):
    """Encode + normalise un DataFrame brut, comme à l'entraînement."""
    x_new = x_new[feature_cols].copy()
    for col in cat_cols:
        x_new[col] = encoders[col].transform(x_new[col].astype(str))
    return pd.DataFrame(scaler.transform(x_new), columns=feature_cols)


def predire(df):
    y_pred = rf.predict(preparer(df))
    return [classnames[int(p)] for p in y_pred]


# ---------- Interface ----------
st.title("🏦 Prédire la souscription bancaire")
st.write(
    "Ce modèle de Machine Learning prédit si un client souscrira ou non à un dépôt à terme "
    "à partir de son âge, sa profession, sa situation matrimoniale, son niveau d'études, "
    "ses prêts (housing, loan) et les informations sur les contacts et campagnes précédentes."
)

onglet1, onglet2 = st.tabs(["Prédiction simple", "Prédiction multiple"])

# ----- Onglet 1 : un seul client -----
with onglet1:
    with st.form("formulaire"):
        col_g, col_d = st.columns(2)
        valeurs = {}
        valeurs["age"] = col_g.number_input("age", min_value=17, max_value=100, value=40, step=1)

        for i, col in enumerate(cat_cols):
            zone = col_d if i % 2 == 0 else col_g
            valeurs[col] = zone.selectbox(col, list(uniques[col]))

        envoyer = st.form_submit_button("Prédire", type="primary")

    if envoyer:
        try:
            resultat = predire(pd.DataFrame([valeurs]))[0]
            if resultat == "Dépôt":
                st.success(f"Résultat de la souscription : **{resultat}**")
            else:
                st.warning(f"Résultat de la souscription : **{resultat}**")
        except Exception as e:
            st.error(f"Erreur : {type(e).__name__} : {e}")

# ----- Onglet 2 : fichier CSV -----
with onglet2:
    st.write("Le fichier CSV doit contenir les colonnes : " + ", ".join(feature_cols) + ".")
    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])

    if fichier is not None:
        df_input = pd.read_csv(fichier)
        # Les fichiers Bank Marketing sont souvent séparés par des « ; »
        if len(df_input.columns) == 1:
            fichier.seek(0)
            df_input = pd.read_csv(fichier, sep=";")

        manquantes = [c for c in feature_cols if c not in df_input.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
        else:
            try:
                df_input["prediction"] = predire(df_input)
                st.dataframe(df_input, use_container_width=True)
                st.write(df_input["prediction"].value_counts())
                st.download_button(
                    "Télécharger le CSV avec les prédictions",
                    df_input.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_avec_resultats.csv",
                    mime="text/csv",
                )
            except Exception as e:
                st.error(f"Erreur : {type(e).__name__} : {e}")
                