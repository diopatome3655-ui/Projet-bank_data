"""
Application Streamlit — Prédiction de souscription à un dépôt à terme (Bank Marketing)
Modèle : Random Forest (scikit-learn)

Fichiers nécessaires (à côté de app.py) :
    encoders.joblib, uniques.joblib, scaler.joblib, rf_model.joblib
Les illustrations sont intégrées directement dans ce fichier.

Lancer en local :  streamlit run app.py
"""

import base64
from pathlib import Path

import altair as alt
import joblib as jb
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
st.set_page_config(page_title="BankPredict — Souscription bancaire", page_icon="🏦",
                   layout="wide", initial_sidebar_state="expanded")

DOSSIER = Path(__file__).parent
AUTEUR = "Mamadou Diop"
classnames = ["Pas de dépôt", "Dépôt"]

# ---------------------------------------------------------------------------
# Libellés en français (affichage uniquement : les valeurs envoyées au modèle
# restent celles de l'entraînement)
# ---------------------------------------------------------------------------
LIBELLES = {
    "age": "Âge", "job": "Profession", "marital": "Situation familiale",
    "education": "Niveau d'études", "default": "Défaut de crédit",
    "housing": "Prêt immobilier", "loan": "Prêt personnel",
    "contact": "Moyen de contact", "month": "Mois du dernier contact",
    "day_of_week": "Jour du dernier contact", "poutcome": "Résultat de la campagne précédente",
    "balance": "Solde moyen (€)", "day": "Jour du mois", "campaign": "Nombre d'appels (campagne)",
    "pdays": "Jours depuis le dernier contact", "previous": "Contacts précédents",
    "duration": "Durée de l'appel (s)", "emp.var.rate": "Taux de variation de l'emploi",
    "cons.price.idx": "Indice des prix", "cons.conf.idx": "Indice de confiance",
    "euribor3m": "Euribor 3 mois", "nr.employed": "Nombre d'employés",
}
VALEURS = {
    "admin.": "Employé administratif", "blue-collar": "Ouvrier", "entrepreneur": "Entrepreneur",
    "housemaid": "Employé(e) de maison", "management": "Cadre / Manager", "retired": "Retraité",
    "self-employed": "Indépendant", "services": "Services", "student": "Étudiant",
    "technician": "Technicien", "unemployed": "Sans emploi", "unknown": "Inconnu",
    "married": "Marié(e)", "single": "Célibataire", "divorced": "Divorcé(e) / Veuf(ve)",
    "basic.4y": "Primaire (4 ans)", "basic.6y": "Primaire (6 ans)", "basic.9y": "Collège (9 ans)",
    "high.school": "Lycée", "illiterate": "Non scolarisé", "professional.course": "Formation professionnelle",
    "university.degree": "Diplôme universitaire", "primary": "Primaire", "secondary": "Secondaire",
    "tertiary": "Supérieur", "yes": "Oui", "no": "Non",
    "cellular": "Téléphone mobile", "telephone": "Téléphone fixe",
    "jan": "Janvier", "feb": "Février", "mar": "Mars", "apr": "Avril", "may": "Mai", "jun": "Juin",
    "jul": "Juillet", "aug": "Août", "sep": "Septembre", "oct": "Octobre", "nov": "Novembre", "dec": "Décembre",
    "mon": "Lundi", "tue": "Mardi", "wed": "Mercredi", "thu": "Jeudi", "fri": "Vendredi",
    "nonexistent": "Aucune campagne", "failure": "Échec", "success": "Succès", "other": "Autre",
}
GROUPES = {
    "👤 Profil du client": ["age", "job", "marital", "education"],
    "💳 Situation financière": ["default", "balance", "housing", "loan"],
    "📞 Campagne marketing": ["contact", "month", "day_of_week", "day", "campaign", "pdays",
                             "previous", "poutcome", "duration"],
}


def libelle(col):
    return LIBELLES.get(col, col)


def valeur_fr(v):
    return VALEURS.get(str(v), str(v))


ILLUSTRATIONS = {
    "hero.svg": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 320" role="img" aria-label="Banque, graphique et intelligence artificielle">
  <defs>
    <linearGradient id="gold" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fde68a"/><stop offset="1" stop-color="#f59e0b"/></linearGradient>
    <linearGradient id="bar" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#93c5fd"/><stop offset="1" stop-color="#3b82f6"/></linearGradient>
    <linearGradient id="bank" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#dbeafe"/></linearGradient>
    <filter id="sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#0b1a3a" flood-opacity=".35"/></filter>
  </defs>
  <!-- halo -->
  <circle cx="300" cy="165" r="140" fill="#ffffff" opacity=".06"/>
  <circle cx="300" cy="165" r="100" fill="#ffffff" opacity=".06"/>
  <!-- réseau de neurones -->
  <g stroke="#bfdbfe" stroke-width="1.4" opacity=".55">
    <line x1="420" y1="60" x2="470" y2="100"/><line x1="420" y1="60" x2="470" y2="150"/>
    <line x1="420" y1="130" x2="470" y2="100"/><line x1="420" y1="130" x2="470" y2="150"/>
    <line x1="420" y1="200" x2="470" y2="150"/><line x1="420" y1="200" x2="470" y2="100"/>
    <line x1="470" y1="100" x2="505" y2="125"/><line x1="470" y1="150" x2="505" y2="125"/>
  </g>
  <g fill="#e0f2fe"><circle cx="420" cy="60" r="7"/><circle cx="420" cy="130" r="7"/><circle cx="420" cy="200" r="7"/>
    <circle cx="470" cy="100" r="7"/><circle cx="470" cy="150" r="7"/></g>
  <circle cx="505" cy="125" r="9" fill="#fbbf24"/>
  <!-- banque -->
  <g filter="url(#sh)">
    <polygon points="200,92 300,48 400,92" fill="url(#bank)"/>
    <rect x="206" y="92" width="188" height="14" rx="3" fill="#eff6ff"/>
    <g fill="#ffffff"><rect x="220" y="112" width="18" height="98" rx="3"/><rect x="262" y="112" width="18" height="98" rx="3"/>
      <rect x="320" y="112" width="18" height="98" rx="3"/><rect x="362" y="112" width="18" height="98" rx="3"/></g>
    <rect x="200" y="210" width="200" height="14" rx="3" fill="#eff6ff"/>
    <rect x="188" y="224" width="224" height="14" rx="3" fill="#dbeafe"/>
    <circle cx="300" cy="76" r="10" fill="url(#gold)"/>
  </g>
  <!-- graphique -->
  <g filter="url(#sh)">
    <rect x="28" y="190" width="26" height="60" rx="5" fill="url(#bar)"/>
    <rect x="64" y="160" width="26" height="90" rx="5" fill="url(#bar)"/>
    <rect x="100" y="125" width="26" height="125" rx="5" fill="url(#bar)"/>
    <rect x="136" y="88" width="26" height="162" rx="5" fill="url(#gold)"/>
  </g>
  <polyline points="20,180 70,150 108,112 150,70" fill="none" stroke="#fbbf24" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  <polygon points="150,70 134,72 146,84" fill="#fbbf24"/>
  <!-- pièces -->
  <g filter="url(#sh)">
    <ellipse cx="440" cy="276" rx="34" ry="11" fill="#d97706"/><rect x="406" y="258" width="68" height="18" fill="#f59e0b"/><ellipse cx="440" cy="258" rx="34" ry="11" fill="url(#gold)"/>
    <ellipse cx="440" cy="248" rx="34" ry="11" fill="#d97706"/><rect x="406" y="232" width="68" height="16" fill="#f59e0b"/><ellipse cx="440" cy="232" rx="34" ry="11" fill="url(#gold)"/>
    <text x="440" y="237" font-family="Arial, sans-serif" font-weight="700" font-size="14" fill="#92400e" text-anchor="middle">€</text>
  </g>
  <!-- sol -->
  <rect x="10" y="252" width="160" height="3" rx="1.5" fill="#bfdbfe" opacity=".6"/>
</svg>""",
    "succes.svg": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#34d399"/><stop offset="1" stop-color="#059669"/></linearGradient>
  <linearGradient id="c" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fde68a"/><stop offset="1" stop-color="#f59e0b"/></linearGradient></defs>
  <circle cx="60" cy="60" r="56" fill="#ecfdf5"/>
  <ellipse cx="60" cy="90" rx="30" ry="9" fill="#d97706"/><rect x="30" y="76" width="60" height="14" fill="#f59e0b"/><ellipse cx="60" cy="76" rx="30" ry="9" fill="url(#c)"/>
  <circle cx="60" cy="46" r="26" fill="url(#g)"/>
  <polyline points="47,46 56,55 74,37" fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
</svg>""",
    "echec.svg": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="r" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fb923c"/><stop offset="1" stop-color="#ea580c"/></linearGradient></defs>
  <circle cx="60" cy="60" r="56" fill="#fff7ed"/>
  <rect x="38" y="24" width="44" height="72" rx="8" fill="#334155"/><rect x="43" y="32" width="34" height="52" rx="3" fill="#e2e8f0"/>
  <circle cx="60" cy="90" r="3" fill="#94a3b8"/>
  <circle cx="82" cy="34" r="17" fill="url(#r)"/>
  <g stroke="#fff" stroke-width="5" stroke-linecap="round"><line x1="75" y1="27" x2="89" y2="41"/><line x1="89" y1="27" x2="75" y2="41"/></g>
</svg>""",
    "logo.svg": """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs><linearGradient id="b" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1d4ed8"/><stop offset="1" stop-color="#0f2a5c"/></linearGradient></defs>
  <rect width="64" height="64" rx="16" fill="url(#b)"/>
  <polygon points="14,26 32,15 50,26" fill="#fff"/>
  <g fill="#fff"><rect x="18" y="29" width="5" height="16" rx="1"/><rect x="29.5" y="29" width="5" height="16" rx="1"/><rect x="41" y="29" width="5" height="16" rx="1"/></g>
  <rect x="14" y="47" width="36" height="4" rx="2" fill="#fbbf24"/>
</svg>""",
}


def svg_base64(nom):
    return base64.b64encode(ILLUSTRATIONS[nom].encode("utf-8")).decode()


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, input, select, textarea {
    font-family: 'Inter', sans-serif;
}
.stApp {background: #f6f8fc;}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px;}
#MainMenu, footer {visibility: hidden;}

.hero {
    background: linear-gradient(120deg, #0f2a5c 0%, #1d4ed8 60%, #2563eb 100%);
    border-radius: 22px; padding: 30px 34px; color: #fff;
    display: flex; align-items: center; justify-content: space-between; gap: 24px;
    box-shadow: 0 18px 40px -18px rgba(15, 42, 92, .55); margin-bottom: 1.4rem;
}
.hero h1 {color: #fff; font-size: 2.15rem; font-weight: 800; margin: 0 0 .4rem 0; line-height: 1.15;}
.hero p {color: #dbeafe; font-size: 1.02rem; margin: 0 0 1rem 0; max-width: 560px;}
.hero img {width: 380px; max-width: 42%; flex-shrink: 0;}
.badge {display: inline-block; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
        color: #fff; padding: 5px 12px; border-radius: 999px; font-size: .82rem; font-weight: 600; margin: 0 6px 6px 0;}

.kpi {background: #fff; border-radius: 16px; padding: 18px 20px; border: 1px solid #e5eaf3;
      box-shadow: 0 6px 18px -12px rgba(15, 42, 92, .25);}
.kpi .lbl {color: #64748b; font-size: .82rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}
.kpi .val {color: #0f172a; font-size: 1.55rem; font-weight: 800; margin-top: 2px; white-space: nowrap;
           overflow: hidden; text-overflow: ellipsis;}

.section {font-weight: 700; font-size: 1.02rem; color: #0f2a5c; margin: .3rem 0 .5rem 0;
          padding-bottom: .35rem; border-bottom: 2px solid #e0e7ff;}

.result {border-radius: 20px; padding: 22px 24px; display: flex; gap: 20px; align-items: center;
         box-shadow: 0 10px 30px -16px rgba(15, 42, 92, .35);}
.result.ok {background: linear-gradient(135deg, #ecfdf5, #d1fae5); border: 1px solid #a7f3d0;}
.result.ko {background: linear-gradient(135deg, #fff7ed, #ffedd5); border: 1px solid #fed7aa;}
.result img {width: 96px; height: 96px; flex-shrink: 0;}
.result .titre {font-size: 1.45rem; font-weight: 800; margin: 0;}
.result.ok .titre {color: #047857;}
.result.ko .titre {color: #c2410c;}
.result .texte {color: #334155; margin: .35rem 0 0 0; font-size: .98rem;}

div[data-testid="stForm"] {background: #fff; border-radius: 20px; border: 1px solid #e5eaf3;
                           padding: 1.4rem 1.6rem; box-shadow: 0 10px 30px -22px rgba(15, 42, 92, .4);}
.stTabs [data-baseweb="tab-list"] {gap: 18px;}
.stTabs [data-baseweb="tab"] p {font-weight: 600; font-size: 1rem;}
.stButton button, .stDownloadButton button, div[data-testid="stFormSubmitButton"] button {
    border-radius: 12px; font-weight: 700; padding: .6rem 1.4rem;}
section[data-testid="stSidebar"] {background: linear-gradient(180deg, #0f2a5c 0%, #13317a 100%);}
section[data-testid="stSidebar"] * {color: #e2e8f0 !important;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.15);}
.footer {text-align: center; color: #94a3b8; font-size: .85rem; margin-top: 2.5rem;}
@media (max-width: 800px) {.hero {flex-direction: column; text-align: center;} .hero img {max-width: 80%;}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chargement du modèle et des objets de préparation
# ---------------------------------------------------------------------------
@st.cache_resource
def charger_objets():
    encoders = jb.load(DOSSIER / "encoders.joblib")
    uniques = jb.load(DOSSIER / "uniques.joblib")
    scaler = jb.load(DOSSIER / "scaler.joblib")
    rf = jb.load(DOSSIER / "rf_model.joblib")
    return encoders, uniques, scaler, rf


try:
    encoders, uniques, scaler, rf = charger_objets()
except FileNotFoundError as e:
    st.error(f"Fichier introuvable : {e.filename}. Vérifie que les fichiers .joblib sont à la racine du dépôt.")
    st.stop()

# Colonnes lues dans les objets sauvegardés (toujours identiques à l'entraînement)
if hasattr(scaler, "feature_names_in_"):
    feature_cols = list(scaler.feature_names_in_)
elif hasattr(rf, "feature_names_in_"):
    feature_cols = list(rf.feature_names_in_)
else:
    st.error("Impossible de retrouver les colonnes du modèle (scaler entraîné sur un tableau NumPy).")
    st.stop()

# ---------------------------------------------------------------------------
# Encodage : s'adapte automatiquement au format de encoders.joblib
#   - dictionnaire {colonne: LabelEncoder}
#   - un seul OrdinalEncoder entraîné sur toutes les colonnes catégorielles
#   - une liste d'encodeurs (dans l'ordre des colonnes de uniques)
# ---------------------------------------------------------------------------
def _cles_uniques():
    if isinstance(uniques, dict):
        return list(uniques.keys())
    if hasattr(uniques, "index"):          # Series pandas
        return list(uniques.index)
    return []


if isinstance(encoders, dict):
    MODE = "dict"
    ENC = {c: encoders[c] for c in feature_cols if c in encoders}
    cat_cols = list(ENC)
elif hasattr(encoders, "categories_"):    # OrdinalEncoder / OneHotEncoder unique
    MODE = "global"
    if hasattr(encoders, "feature_names_in_"):
        cat_cols = [c for c in encoders.feature_names_in_]
    else:
        cat_cols = [c for c in _cles_uniques() if c in feature_cols]
    ENC = {c: list(cats) for c, cats in zip(cat_cols, encoders.categories_)}
elif isinstance(encoders, (list, tuple)):
    MODE = "dict"
    cles = [c for c in _cles_uniques() if c in feature_cols]
    if len(cles) != len(encoders):
        cles = [c for c in feature_cols if c != "age"][:len(encoders)]
    ENC = dict(zip(cles, encoders))
    cat_cols = list(ENC)
else:
    st.error(f"Format de encoders.joblib non reconnu : {type(encoders).__name__}. "
             "Envoie ce message à ton formateur.")
    st.stop()

num_cols = [c for c in feature_cols if c not in cat_cols]


def choix_possibles(col):
    if MODE == "global":
        return [str(v) for v in ENC[col]]
    enc = ENC[col]
    if hasattr(enc, "classes_"):
        return [str(v) for v in enc.classes_]
    if isinstance(uniques, dict) and col in uniques:
        return [str(v) for v in uniques[col]]
    return []


def preparer(x_new):
    """Encode + normalise un DataFrame brut, comme à l'entraînement."""
    x_new = x_new[feature_cols].copy()
    if MODE == "global":
        bloc = x_new[cat_cols].astype(str)
        # remettre les types d'origine (ex. nombres) si l'encodeur les attend
        for col in cat_cols:
            if len(ENC[col]) and not isinstance(ENC[col][0], str):
                try:
                    bloc[col] = pd.to_numeric(bloc[col])
                except ValueError:
                    pass
        x_new[cat_cols] = encoders.transform(bloc)
    else:
        for col in cat_cols:
            x_new[col] = ENC[col].transform(x_new[col].astype(str))
    return pd.DataFrame(scaler.transform(x_new), columns=feature_cols)


def predire(df):
    X = preparer(df)
    probas = rf.predict_proba(X)[:, 1]
    y_pred = rf.predict(X)
    return [classnames[int(p)] for p in y_pred], probas


def jauge(proba):
    """Anneau de probabilité (Altair, inclus avec Streamlit)."""
    couleur = "#10b981" if proba >= 0.5 else "#f97316"
    data = pd.DataFrame({"part": ["Dépôt", "Reste"], "valeur": [proba, 1 - proba]})
    anneau = alt.Chart(data).mark_arc(innerRadius=72, outerRadius=98, cornerRadius=6).encode(
        theta=alt.Theta("valeur:Q", stack=True, sort=None),
        color=alt.Color("part:N", scale=alt.Scale(domain=["Dépôt", "Reste"], range=[couleur, "#e2e8f0"]),
                        legend=None),
        tooltip=[alt.Tooltip("part:N", title=""), alt.Tooltip("valeur:Q", format=".1%", title="Part")],
    )
    texte = alt.Chart(pd.DataFrame({"t": [f"{proba:.0%}"]})).mark_text(
        fontSize=34, fontWeight=800, color="#0f172a", dy=-6).encode(text="t:N")
    sous_texte = alt.Chart(pd.DataFrame({"t": ["probabilité de dépôt"]})).mark_text(
        fontSize=12, color="#64748b", dy=22).encode(text="t:N")
    return (anneau + texte + sous_texte).properties(width=230, height=230).configure_view(stroke=None)


def carte_kpi(colonne, label, valeur):
    colonne.markdown(f'<div class="kpi"><div class="lbl">{label}</div><div class="val">{valeur}</div></div>',
                     unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f'<img src="data:image/svg+xml;base64,{svg_base64("logo.svg")}" width="58">',
                unsafe_allow_html=True)
    st.markdown("## BankPredict")
    st.caption("Aide à la décision pour les campagnes de marketing bancaire")
    st.divider()
    st.markdown("**🎯 Objectif**")
    st.write("Prédire si un client va souscrire à un **dépôt à terme** après un appel de la banque.")
    st.markdown("**🧠 Modèle**")
    st.write(f"Random Forest · {getattr(rf, 'n_estimators', '?')} arbres · {len(feature_cols)} variables")
    st.markdown("**🗂️ Données**")
    st.write("Bank Marketing — UCI Machine Learning Repository")
    st.divider()
    st.markdown(f"**👨🏾‍💻 Réalisé par**  \n{AUTEUR}")

# ---------------------------------------------------------------------------
# En-tête
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <div>
    <h1>Prédire la souscription<br>à un dépôt à terme</h1>
    <p>Renseignez le profil d'un client : le modèle de Machine Learning estime sa probabilité
       de souscrire et aide la banque à mieux cibler ses appels.</p>
    <span class="badge">🌲 Random Forest</span>
    <span class="badge">🐍 Scikit-learn</span>
    <span class="badge">📊 {len(feature_cols)} variables</span>
  </div>
  <img src="data:image/svg+xml;base64,{svg_base64('hero.svg')}" alt="Illustration banque et intelligence artificielle">
</div>
""", unsafe_allow_html=True)

onglet1, onglet2, onglet3 = st.tabs(["🔮  Prédiction individuelle", "📂  Prédiction par fichier",
                                     "📊  Le modèle"])

# ---------------------------------------------------------------------------
# Onglet 1 : un client
# ---------------------------------------------------------------------------
with onglet1:
    with st.form("formulaire"):
        valeurs = {}
        utilisees = set()
        groupes = {nom: [c for c in cols if c in feature_cols] for nom, cols in GROUPES.items()}
        autres = [c for c in feature_cols if not any(c in g for g in groupes.values())]
        if autres:
            groupes["⚙️ Autres variables"] = autres

        blocs = [(nom, cols) for nom, cols in groupes.items() if cols]
        colonnes_ecran = st.columns(len(blocs))
        for zone, (nom, cols) in zip(colonnes_ecran, blocs):
            with zone:
                st.markdown(f'<div class="section">{nom}</div>', unsafe_allow_html=True)
                for col in cols:
                    if col in cat_cols:
                        valeurs[col] = st.selectbox(libelle(col), choix_possibles(col), format_func=valeur_fr)
                    elif col == "age":
                        valeurs[col] = st.slider(libelle(col), 17, 100, 40)
                    else:
                        valeurs[col] = st.number_input(libelle(col), value=0.0)

        st.write("")
        envoyer = st.form_submit_button("🔮  Lancer la prédiction", type="primary", width="stretch")

    if envoyer:
        try:
            resultats, probas = predire(pd.DataFrame([valeurs]))
            resultat, proba = resultats[0], float(probas[0])
            gauche, droite = st.columns([1.7, 1])
            with gauche:
                if resultat == "Dépôt":
                    st.markdown(f"""
                    <div class="result ok">
                      <img src="data:image/svg+xml;base64,{svg_base64('succes.svg')}">
                      <div><p class="titre">Client susceptible de souscrire</p>
                      <p class="texte">Le modèle estime à <b>{proba:.1%}</b> la probabilité que ce client
                      souscrive à un dépôt à terme.</p>
                      <p class="texte">💡 <b>Recommandation :</b> client prioritaire, à contacter en premier.</p></div>
                    </div>""", unsafe_allow_html=True)
                    st.balloons()
                else:
                    st.markdown(f"""
                    <div class="result ko">
                      <img src="data:image/svg+xml;base64,{svg_base64('echec.svg')}">
                      <div><p class="titre">Souscription peu probable</p>
                      <p class="texte">Le modèle estime à <b>{proba:.1%}</b> seulement la probabilité que ce
                      client souscrive à un dépôt à terme.</p>
                      <p class="texte">💡 <b>Recommandation :</b> client non prioritaire pour cette campagne.</p></div>
                    </div>""", unsafe_allow_html=True)
            with droite:
                st.altair_chart(jauge(proba), width="content")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {type(e).__name__} : {e}")

# ---------------------------------------------------------------------------
# Onglet 2 : fichier CSV
# ---------------------------------------------------------------------------
with onglet2:
    st.markdown("##### Prédire plusieurs clients en une seule fois")
    st.caption("Colonnes attendues : " + ", ".join(f"`{c}`" for c in feature_cols)
               + " — séparateur « , » ou « ; » détecté automatiquement.")
    modele_csv = pd.DataFrame([{c: (40 if c == "age" else (choix_possibles(c)[0] if c in cat_cols else 0))
                                for c in feature_cols}])
    st.download_button("📄 Télécharger un modèle de fichier CSV", modele_csv.to_csv(index=False).encode("utf-8"),
                       "modele_clients.csv", "text/csv")
    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])

    if fichier is not None:
        try:
            df_input = pd.read_csv(fichier, sep=None, engine="python")
        except Exception as e:
            st.error(f"Impossible de lire le fichier : {e}")
            st.stop()

        manquantes = [c for c in feature_cols if c not in df_input.columns]
        if manquantes:
            st.error("Colonnes manquantes : " + ", ".join(manquantes))
        elif df_input.empty:
            st.warning("Le fichier est vide.")
        else:
            try:
                df_input["prediction"], probas = predire(df_input)
                df_input["probabilite_depot"] = probas.round(3)
                n = len(df_input)
                n_oui = int((df_input["prediction"] == "Dépôt").sum())

                k1, k2, k3 = st.columns(3)
                carte_kpi(k1, "Clients analysés", f"{n:,}".replace(",", " "))
                carte_kpi(k2, "Souscriptions prédites", f"{n_oui:,}".replace(",", " "))
                carte_kpi(k3, "Taux de souscription", f"{n_oui / n:.1%}")
                st.write("")

                g, d = st.columns([1, 1.4])
                with g:
                    repartition = df_input["prediction"].value_counts().reset_index()
                    repartition.columns = ["prediction", "nombre"]
                    st.altair_chart(
                        alt.Chart(repartition).mark_arc(innerRadius=55, cornerRadius=4).encode(
                            theta="nombre:Q",
                            color=alt.Color("prediction:N", title="Prédiction",
                                            scale=alt.Scale(domain=classnames, range=["#f97316", "#10b981"])),
                            tooltip=["prediction", "nombre"]).properties(height=260, title="Répartition"),
                        width="stretch")
                with d:
                    st.altair_chart(
                        alt.Chart(df_input).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                                     color="#3b82f6").encode(
                            x=alt.X("probabilite_depot:Q", bin=alt.Bin(maxbins=20), title="Probabilité de dépôt"),
                            y=alt.Y("count():Q", title="Nombre de clients")).properties(
                            height=260, title="Distribution des probabilités"),
                        width="stretch")

                st.dataframe(
                    df_input.sort_values("probabilite_depot", ascending=False), width="stretch", height=380,
                    column_config={"probabilite_depot": st.column_config.ProgressColumn(
                        "Probabilité de dépôt", min_value=0.0, max_value=1.0, format="%.2f")})
                st.download_button("📥 Télécharger les résultats (CSV)",
                                   df_input.to_csv(index=False).encode("utf-8"),
                                   "predictions_avec_resultats.csv", "text/csv", type="primary")
            except ValueError as e:
                st.error(f"Une valeur du fichier n'a pas été vue pendant l'entraînement : {e}")
            except Exception as e:
                st.error(f"Erreur : {type(e).__name__} : {e}")

# ---------------------------------------------------------------------------
# Onglet 3 : le modèle
# ---------------------------------------------------------------------------
with onglet3:
    k1, k2, k3, k4 = st.columns(4)
    carte_kpi(k1, "Algorithme", "Forêt aléatoire")
    carte_kpi(k2, "Nombre d'arbres", getattr(rf, "n_estimators", "—"))
    carte_kpi(k3, "Profondeur max.", getattr(rf, "max_depth", None) or "Illimitée")
    carte_kpi(k4, "Variables", len(feature_cols))
    st.write("")

    if hasattr(rf, "feature_importances_"):
        imp = pd.DataFrame({"variable": [libelle(c) for c in feature_cols],
                            "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
        st.markdown("##### Quelles variables influencent le plus la décision ?")
        st.altair_chart(
            alt.Chart(imp).mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(
                x=alt.X("importance:Q", title="Importance", axis=alt.Axis(format="%")),
                y=alt.Y("variable:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300, labelFontSize=12)),
                color=alt.Color("importance:Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["variable", alt.Tooltip("importance:Q", format=".1%")]).properties(height=34 * len(imp)),
            width="stretch")

    with st.expander("📘 Comment fonctionne une forêt aléatoire (Random Forest) ?"):
        st.write("""
Une **forêt aléatoire** combine des centaines d'**arbres de décision**. Chaque arbre est entraîné sur un
échantillon différent des clients et pose une série de questions (« le client a-t-il un prêt immobilier ? »,
« la campagne précédente a-t-elle réussi ? »…). La prédiction finale est le **vote majoritaire** des arbres,
et la probabilité affichée correspond à la proportion d'arbres qui votent « Dépôt ».
""")
    with st.expander("🛠️ Préparation des données"):
        st.write("""
1. Les variables catégorielles sont **encodées** en nombres (LabelEncoder).
2. Toutes les variables sont **normalisées** (StandardScaler : moyenne 0, écart-type 1).
3. Les mêmes objets d'encodage et de normalisation sont réutilisés dans l'application,
   pour que chaque client soit transformé **exactement comme à l'entraînement**.
""")

st.markdown(f'<div class="footer">BankPredict · Projet de Machine Learning réalisé par <b>{AUTEUR}</b> · '
            f'Streamlit & Scikit-learn</div>', unsafe_allow_html=True)