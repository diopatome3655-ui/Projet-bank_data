import base64                      # AJOUT : pour afficher les illustrations
import altair as alt               # AJOUT : graphiques (installé avec Streamlit)
import pandas as pd
import joblib as jb
import streamlit as st
from pathlib import Path           # AJOUT : chemins fiables en local et sur Streamlit Cloud

st.set_page_config(page_title="Prédiction de souscription bancaire", page_icon="🏦", layout="wide")

DOSSIER = Path(__file__).parent    # AJOUT : dossier où se trouve App.py


# ---------- Chargement des objets (une seule fois grâce au cache) ----------
@st.cache_resource
def charger_objets():
    encoders = jb.load(DOSSIER / "encoders.joblib")   # MODIFIÉ : chemin complet
    uniques = jb.load(DOSSIER / "uniques.joblib")
    scaler = jb.load(DOSSIER / "scaler.joblib")
    rf = jb.load(DOSSIER / "rf_model.joblib")
    return encoders, uniques, scaler, rf


encoders, uniques, scaler, rf = charger_objets()

classnames = ["Pas de Dépôt", "Dépôt"]

# MODIFIÉ : les colonnes sont lues dans le scaler, pour être EXACTEMENT celles de
# l'entraînement (c'est ce qui provoquait l'erreur KeyError 'default').
if hasattr(scaler, "feature_names_in_"):
    feature_cols = list(scaler.feature_names_in_)
else:
    feature_cols = ["age", "job", "marital", "education", "default", "housing",
                    "loan", "contact", "month", "day_of_week", "poutcome"]

# MODIFIÉ : toutes les colonnes sauf l'âge sont catégorielles
num_cols = [c for c in feature_cols if c == "age"]
cat_cols = [c for c in feature_cols if c not in num_cols]


# AJOUT : encoders.joblib peut être un dictionnaire {colonne: LabelEncoder},
# un seul OrdinalEncoder pour toutes les colonnes, ou une liste d'encodeurs.
# Cette partie s'adapte automatiquement au format sauvegardé.
if isinstance(encoders, dict):
    encodeurs_par_col = encoders
elif isinstance(encoders, (list, tuple)):
    encodeurs_par_col = dict(zip(cat_cols, encoders))
else:
    encodeurs_par_col = None          # un seul encodeur pour toutes les colonnes


def modalites(col):
    """AJOUT : valeurs possibles d'une colonne (celles vues à l'entraînement)."""
    if encodeurs_par_col is not None and hasattr(encodeurs_par_col.get(col), "classes_"):
        return [str(v) for v in encodeurs_par_col[col].classes_]
    if encodeurs_par_col is None and hasattr(encoders, "categories_"):
        noms = list(getattr(encoders, "feature_names_in_", cat_cols))
        return [str(v) for v in encoders.categories_[noms.index(col)]]
    return [str(v) for v in uniques[col]]


def preparer(x_new):
    """Encode + normalise un DataFrame brut, comme à l'entraînement."""
    x_new = x_new[feature_cols].copy()
    if encodeurs_par_col is not None:                       # MODIFIÉ
        for col in cat_cols:
            x_new[col] = encodeurs_par_col[col].transform(x_new[col].astype(str))
    else:                                                   # AJOUT
        noms = list(getattr(encoders, "feature_names_in_", cat_cols))
        x_new[noms] = encoders.transform(x_new[noms].astype(str))
    return pd.DataFrame(scaler.transform(x_new), columns=feature_cols)


def predire(df):
    X = preparer(df)
    y_pred = rf.predict(X)
    probas = rf.predict_proba(X)[:, 1]                     # AJOUT : probabilité de dépôt
    return [classnames[int(p)] for p in y_pred], probas


# ======================= AJOUT : présentation =======================
# Libellés en français (affichage seulement : le modèle reçoit les valeurs d'origine)
LIBELLES = {"age": "Âge", "job": "Profession", "marital": "Situation familiale",
            "education": "Niveau d'études", "default": "Défaut de crédit",
            "housing": "Prêt immobilier", "loan": "Prêt personnel", "contact": "Moyen de contact",
            "month": "Mois du dernier contact", "day_of_week": "Jour du dernier contact",
            "poutcome": "Résultat de la campagne précédente"}
TRADUCTIONS = {
    "admin.": "Employé administratif", "blue-collar": "Ouvrier", "entrepreneur": "Entrepreneur",
    "housemaid": "Employé(e) de maison", "management": "Cadre / Manager", "retired": "Retraité",
    "self-employed": "Indépendant", "services": "Services", "student": "Étudiant",
    "technician": "Technicien", "unemployed": "Sans emploi", "unknown": "Inconnu",
    "married": "Marié(e)", "single": "Célibataire", "divorced": "Divorcé(e) / Veuf(ve)",
    "basic.4y": "Primaire (4 ans)", "basic.6y": "Primaire (6 ans)", "basic.9y": "Collège (9 ans)",
    "high.school": "Lycée", "illiterate": "Non scolarisé", "professional.course": "Formation professionnelle",
    "university.degree": "Diplôme universitaire", "yes": "Oui", "no": "Non",
    "cellular": "Téléphone mobile", "telephone": "Téléphone fixe",
    "jan": "Janvier", "feb": "Février", "mar": "Mars", "apr": "Avril", "may": "Mai", "jun": "Juin",
    "jul": "Juillet", "aug": "Août", "sep": "Septembre", "oct": "Octobre", "nov": "Novembre", "dec": "Décembre",
    "mon": "Lundi", "tue": "Mardi", "wed": "Mercredi", "thu": "Jeudi", "fri": "Vendredi",
    "nonexistent": "Aucune campagne", "failure": "Échec", "success": "Succès"}

# Illustrations dessinées pour le projet (SVG intégrés : aucun fichier image à gérer)
IMAGE_BANQUE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 320"><defs>
<linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fde68a"/><stop offset="1" stop-color="#f59e0b"/></linearGradient>
<linearGradient id="b" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#93c5fd"/><stop offset="1" stop-color="#3b82f6"/></linearGradient></defs>
<circle cx="300" cy="165" r="140" fill="#fff" opacity=".06"/><circle cx="300" cy="165" r="100" fill="#fff" opacity=".06"/>
<g stroke="#bfdbfe" stroke-width="1.4" opacity=".55"><line x1="420" y1="60" x2="470" y2="100"/><line x1="420" y1="60" x2="470" y2="150"/>
<line x1="420" y1="130" x2="470" y2="100"/><line x1="420" y1="130" x2="470" y2="150"/><line x1="420" y1="200" x2="470" y2="150"/>
<line x1="420" y1="200" x2="470" y2="100"/><line x1="470" y1="100" x2="505" y2="125"/><line x1="470" y1="150" x2="505" y2="125"/></g>
<g fill="#e0f2fe"><circle cx="420" cy="60" r="7"/><circle cx="420" cy="130" r="7"/><circle cx="420" cy="200" r="7"/>
<circle cx="470" cy="100" r="7"/><circle cx="470" cy="150" r="7"/></g><circle cx="505" cy="125" r="9" fill="#fbbf24"/>
<polygon points="200,92 300,48 400,92" fill="#fff"/><rect x="206" y="92" width="188" height="14" rx="3" fill="#eff6ff"/>
<g fill="#fff"><rect x="220" y="112" width="18" height="98" rx="3"/><rect x="262" y="112" width="18" height="98" rx="3"/>
<rect x="320" y="112" width="18" height="98" rx="3"/><rect x="362" y="112" width="18" height="98" rx="3"/></g>
<rect x="200" y="210" width="200" height="14" rx="3" fill="#eff6ff"/><rect x="188" y="224" width="224" height="14" rx="3" fill="#dbeafe"/>
<circle cx="300" cy="76" r="10" fill="url(#g)"/>
<rect x="28" y="190" width="26" height="60" rx="5" fill="url(#b)"/><rect x="64" y="160" width="26" height="90" rx="5" fill="url(#b)"/>
<rect x="100" y="125" width="26" height="125" rx="5" fill="url(#b)"/><rect x="136" y="88" width="26" height="162" rx="5" fill="url(#g)"/>
<polyline points="20,180 70,150 108,112 150,70" fill="none" stroke="#fbbf24" stroke-width="4" stroke-linecap="round"/>
<polygon points="150,70 134,72 146,84" fill="#fbbf24"/>
<ellipse cx="440" cy="276" rx="34" ry="11" fill="#d97706"/><rect x="406" y="258" width="68" height="18" fill="#f59e0b"/>
<ellipse cx="440" cy="258" rx="34" ry="11" fill="url(#g)"/><ellipse cx="440" cy="248" rx="34" ry="11" fill="#d97706"/>
<rect x="406" y="232" width="68" height="16" fill="#f59e0b"/><ellipse cx="440" cy="232" rx="34" ry="11" fill="url(#g)"/>
<text x="440" y="237" font-family="Arial" font-weight="700" font-size="14" fill="#92400e" text-anchor="middle">€</text></svg>"""
IMAGE_OUI = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120"><circle cx="60" cy="60" r="56" fill="#ecfdf5"/>
<ellipse cx="60" cy="90" rx="30" ry="9" fill="#d97706"/><rect x="30" y="76" width="60" height="14" fill="#f59e0b"/>
<ellipse cx="60" cy="76" rx="30" ry="9" fill="#fbbf24"/><circle cx="60" cy="46" r="26" fill="#10b981"/>
<polyline points="47,46 56,55 74,37" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/></svg>"""
IMAGE_NON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120"><circle cx="60" cy="60" r="56" fill="#fff7ed"/>
<rect x="38" y="24" width="44" height="72" rx="8" fill="#334155"/><rect x="43" y="32" width="34" height="52" rx="3" fill="#e2e8f0"/>
<circle cx="60" cy="90" r="3" fill="#94a3b8"/><circle cx="82" cy="34" r="17" fill="#f97316"/>
<g stroke="#fff" stroke-width="5" stroke-linecap="round"><line x1="75" y1="27" x2="89" y2="41"/><line x1="89" y1="27" x2="75" y2="41"/></g></svg>"""


def image(svg, largeur):
    code = base64.b64encode(svg.encode("utf-8")).decode()
    return f'<img src="data:image/svg+xml;base64,{code}" style="width:{largeur}">'


st.markdown("""
<style>
.stApp {background: #f6f8fc;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0f2a5c, #1d4ed8 60%, #2563eb); border-radius: 22px;
       padding: 28px 32px; color: #fff; display: flex; align-items: center; justify-content: space-between;
       gap: 20px; box-shadow: 0 18px 40px -18px rgba(15,42,92,.55); margin-bottom: 1.3rem;}
.hero h1 {color: #fff; font-size: 2.1rem; font-weight: 800; margin: 0 0 .5rem 0; line-height: 1.15;}
.hero p {color: #dbeafe; font-size: 1rem; margin: 0 0 .9rem 0; max-width: 560px;}
.badge {display: inline-block; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.3);
        padding: 4px 12px; border-radius: 999px; font-size: .82rem; font-weight: 600; margin: 0 6px 6px 0;}
div[data-testid="stForm"] {background: #fff; border-radius: 18px; border: 1px solid #e5eaf3;
                           box-shadow: 0 10px 30px -22px rgba(15,42,92,.4);}
.carte {border-radius: 18px; padding: 20px 22px; display: flex; gap: 18px; align-items: center;}
.carte.oui {background: linear-gradient(135deg, #ecfdf5, #d1fae5); border: 1px solid #a7f3d0;}
.carte.non {background: linear-gradient(135deg, #fff7ed, #ffedd5); border: 1px solid #fed7aa;}
.carte h3 {margin: 0; font-size: 1.4rem; font-weight: 800;}
.carte.oui h3 {color: #047857;} .carte.non h3 {color: #c2410c;}
.carte p {margin: .3rem 0 0 0; color: #334155;}
.kpi {background: #fff; border: 1px solid #e5eaf3; border-radius: 16px; padding: 16px 18px;}
.kpi span {color: #64748b; font-size: .8rem; font-weight: 600; text-transform: uppercase;}
.kpi div {font-size: 1.6rem; font-weight: 800; color: #0f172a;}
.stTabs [data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}
.stTabs [aria-selected="true"] p {color: #1d4ed8;}
.stTabs [data-baseweb="tab-highlight"] {background-color: #1d4ed8;}
button[kind="primary"], button[kind="primaryFormSubmit"], [data-testid^="stBaseButton-primary"] {
    background: #1d4ed8 !important; border-color: #1d4ed8 !important; color: #fff !important;
    border-radius: 12px; font-weight: 700;}
button[kind="primary"]:hover, [data-testid^="stBaseButton-primary"]:hover {background: #1e40af !important;}
.pied {text-align: center; color: #94a3b8; font-size: .85rem; margin-top: 2rem;}
@media (max-width: 800px) {.hero {flex-direction: column; text-align: center;}}
</style>""", unsafe_allow_html=True)


def kpi(zone, titre, valeur):
    zone.markdown(f'<div class="kpi"><span>{titre}</span><div>{valeur}</div></div>', unsafe_allow_html=True)


def jauge(proba):
    """Anneau qui affiche la probabilité de dépôt."""
    couleur = "#10b981" if proba >= 0.5 else "#f97316"
    data = pd.DataFrame({"part": ["Dépôt", "Reste"], "valeur": [proba, 1 - proba]})
    anneau = alt.Chart(data).mark_arc(innerRadius=70, outerRadius=95, cornerRadius=6).encode(
        theta=alt.Theta("valeur:Q", stack=True, sort=None),
        color=alt.Color("part:N", scale=alt.Scale(domain=["Dépôt", "Reste"], range=[couleur, "#e2e8f0"]),
                        legend=None))
    texte = alt.Chart(pd.DataFrame({"t": [f"{proba:.0%}"]})).mark_text(
        fontSize=32, fontWeight=800, color="#0f172a", dy=-6).encode(text="t:N")
    legende = alt.Chart(pd.DataFrame({"t": ["probabilité de dépôt"]})).mark_text(
        fontSize=12, color="#64748b", dy=20).encode(text="t:N")
    return (anneau + texte + legende).properties(width=220, height=220).configure_view(stroke=None)


# AJOUT : barre latérale
with st.sidebar:
    st.markdown("## 🏦 BankPredict")
    st.write("Outil d'aide à la décision pour les campagnes de marketing bancaire.")
    st.divider()
    st.markdown("**🧠 Modèle :** Random Forest")
    st.markdown(f"**📊 Variables :** {len(feature_cols)}")
    st.markdown("**🗂️ Données :** Bank Marketing (UCI)")
    st.divider()
    st.caption("Projet réalisé par Mamadou Diop")


# ---------- Interface ----------
# MODIFIÉ : titre et description présentés dans une bannière illustrée
st.markdown(f"""
<div class="hero">
  <div>
    <h1>🏦 Prédire la souscription bancaire</h1>
    <p>Ce modèle de Machine Learning prédit si un client souscrira ou non à un dépôt à terme
    à partir de son âge, sa profession, sa situation matrimoniale, son niveau d'études,
    ses prêts (housing, loan) et les informations sur les contacts et campagnes précédentes.</p>
    <span class="badge">🌲 Random Forest</span><span class="badge">🐍 Scikit-learn</span>
    <span class="badge">📊 {len(feature_cols)} variables</span>
  </div>
  {image(IMAGE_BANQUE, "360px")}
</div>""", unsafe_allow_html=True)

onglet1, onglet2 = st.tabs(["🔮 Prédiction simple", "📂 Prédiction multiple"])

# ----- Onglet 1 : un seul client -----
with onglet1:
    with st.form("formulaire"):
        col_g, col_d = st.columns(2)
        valeurs = {}
        valeurs["age"] = col_g.number_input("Âge", min_value=17, max_value=100, value=40, step=1)

        for i, col in enumerate(cat_cols):
            zone = col_d if i % 2 == 0 else col_g
            # MODIFIÉ : libellés et choix affichés en français
            valeurs[col] = zone.selectbox(LIBELLES.get(col, col), modalites(col),
                                          format_func=lambda v: TRADUCTIONS.get(v, v))

        envoyer = st.form_submit_button("🔮 Prédire", type="primary", width="stretch")

    if envoyer:
        try:
            resultats, probas = predire(pd.DataFrame([valeurs]))
            resultat, proba = resultats[0], float(probas[0])
            # AJOUT : carte illustrée + jauge de probabilité
            gauche, droite = st.columns([1.8, 1])
            with gauche:
                if resultat == "Dépôt":
                    st.markdown(f"""<div class="carte oui">{image(IMAGE_OUI, "90px")}<div>
                        <h3>Résultat de la souscription : {resultat}</h3>
                        <p>Probabilité de souscription : <b>{proba:.1%}</b></p>
                        <p>💡 Client prioritaire, à contacter en premier.</p></div></div>""",
                                unsafe_allow_html=True)
                    st.balloons()
                else:
                    st.markdown(f"""<div class="carte non">{image(IMAGE_NON, "90px")}<div>
                        <h3>Résultat de la souscription : {resultat}</h3>
                        <p>Probabilité de souscription : <b>{proba:.1%}</b></p>
                        <p>💡 Client non prioritaire pour cette campagne.</p></div></div>""",
                                unsafe_allow_html=True)
            with droite:
                st.altair_chart(jauge(proba))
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
                df_input["prediction"], probas = predire(df_input)
                df_input["probabilite_depot"] = probas.round(3)           # AJOUT

                # AJOUT : indicateurs clés
                n = len(df_input)
                n_depot = int((df_input["prediction"] == "Dépôt").sum())
                k1, k2, k3 = st.columns(3)
                kpi(k1, "Clients analysés", n)
                kpi(k2, "Dépôts prédits", n_depot)
                kpi(k3, "Taux de souscription", f"{n_depot / n:.1%}")
                st.write("")

                # AJOUT : graphique de répartition
                repartition = df_input["prediction"].value_counts().reset_index()
                repartition.columns = ["prediction", "nombre"]
                st.altair_chart(
                    alt.Chart(repartition).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
                        x=alt.X("prediction:N", title=None, sort=classnames, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                        y=alt.Y("nombre:Q", title="Nombre de clients"),
                        color=alt.Color("prediction:N", legend=None,
                                        scale=alt.Scale(domain=classnames, range=["#f97316", "#10b981"]))
                    ).properties(height=260, title="Répartition des prédictions"),
                    width="stretch")

                # MODIFIÉ : tableau trié avec barre de probabilité
                st.dataframe(df_input.sort_values("probabilite_depot", ascending=False), width="stretch",
                             column_config={"probabilite_depot": st.column_config.ProgressColumn(
                                 "Probabilité de dépôt", min_value=0.0, max_value=1.0, format="%.2f")})
                st.download_button(
                    "📥 Télécharger le CSV avec les prédictions",
                    df_input.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_avec_resultats.csv",
                    mime="text/csv",
                    type="primary",
                )
            except Exception as e:
                st.error(f"Erreur : {type(e).__name__} : {e}")

# AJOUT : pied de page
st.markdown('<div class="pied">BankPredict · Projet de Machine Learning · Mamadou Diop</div>',
            unsafe_allow_html=True)