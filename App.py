import pandas as pd
import gradio as gr
import joblib as jb
# importer les encodeurs
encoders = jb.load('encoders.joblib')
# importer les valeurs uniques
uniques = jb.load('uniques.joblib')
# importer le normaliseur
scaler = jb.load('scaler.joblib')
# importer le modèle
rf = jb.load('rf_model.joblib')
# Fonction de prédiction simple
classnames = ["Pas de Depôt", "Depôt"]
feature_cols =["age","job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
cat_cols = [c for c in feature_cols if c in uniques]
def preparer(x_new):
    """Encode + normalise un DataFrame brut, comme à l'entraînement."""
    x_new = x_new[feature_cols].copy()
    for col in cat_cols:
        x_new[col] = encoders[col].transform(x_new[col].astype(str))
    return pd.DataFrame(scaler.transform(x_new), columns=feature_cols)

def Pred_func(age, job, marital, education, default,
            housing, loan, contact, month, day_of_week, duration, campaign, pdays, previous, poutcome):
# Créer un DataFrame avec les variables saisies
    x_new = pd.DataFrame([{
                  "age": age, "job": job, "marital": marital, "education": education,
                  "housing": housing, "loan": loan, "contact": contact, "month": month,
                  "day_of_week": day_of_week, "duration": duration, "campaign": campaign,
                  "pdays": pdays, "previous": previous, "poutcome": poutcome}])
    y_pred = rf.predict(preparer(x_new))
    return classnames[int(y_pred[0])]

# Fonction de prédiction multiple
def Pred_func_csv(file):
    # Lire le fichier CSV importé dans Gradio
    df_input = pd.read_csv(file.name)

    # Copie pour le traitement
    df_processed = df_input.copy()

    # Normaliser les données
    x_scaled = scaler.transform(df_processed)

    # Effectuer les prédictions
    predictions_numeric = rf.predict(x_scaled)

    # Récupérer les classes prédites
    classnames_map = ["Pas de Dépôt", "Dépôt"]

    # Ajouter les prédictions au DataFrame
    df_input["prediction"] = [
        classnames_map[int(p)] for p in predictions_numeric
    ]

    # Enregistrer le fichier CSV avec les résultats
    output_path = "predictions_avec_resultats.csv"
    df_input.to_csv(output_path, index=False)

    # Retourner le chemin du fichier
    return output_path

# définir les blocks
def menu(col):
    return gr.Dropdown(choices=uniques[col], value=uniques[col][0], label=col)

inputs = [
    gr.Number(label='age', value=40),
    menu('job'), menu('marital'), menu('education'),
    menu('housing'), menu('loan'), menu('contact'),
    menu('month'), menu('day_of_week'),
    gr.Number(label='duration', value=200),
    gr.Number(label='campaign', value=1),
    gr.Number(label='pdays', value=999),
    gr.Number(label='previous', value=0),
    menu('poutcome'),
]
outputs = gr.Textbox(label='Résultat de la souscription')

interface1 = gr.Interface(
    fn=Pred_func, inputs=inputs, outputs=outputs,
    title="Prédire la souscription bancaire avec une entrée",
    description="""Ce modèle de Machine Learning prédit si un client souscrira ou non à un dépôt
    à terme à partir de son âge, sa profession, sa situation matrimoniale, son niveau d'études,
    ses prêts (housing, loan) et les informations sur les contacts et campagnes précédentes."""
)

interface2 = gr.Interface(
    fn=Pred_func_csv,
    inputs=gr.File(label='Importer un fichier CSV', file_types=['.csv']),
    outputs=gr.File(label='Télécharger le fichier CSV avec les prédictions'),
    title="Prédire la souscription bancaire avec plusieurs entrées",
    description="""Le fichier CSV doit contenir les colonnes : age, job, marital, education,
    housing, loan, contact, month, day_of_week, duration, campaign, pdays, previous, poutcome."""
)

# CORRECTION 10 : TabbedInterface est déjà une application complète (pas besoin de "with demo"),
# et en Gradio 6 le thème se passe à launch()
demo = gr.TabbedInterface([interface1, interface2], ['Prédiction simple', 'Prédiction multiple'])
demo.launch(share=True, debug=True, theme=gr.themes.Soft())