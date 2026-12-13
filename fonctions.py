import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# fonction boxplots
def boxplot_func(df,col):
  plt.figure(figsize=(25,3))
  sns.boxplot(x=df[col])
  plt.show()

import pandas as pd

x = pd.read_pickle("Data/x.pkl")
y = pd.read_pickle("Data/y.pkl")


from sklearn.model_selection import train_test_split
# train (80%), val(10%) et test(10%)
#train : données d'entrainement, val: données utiliser pour évaluer chaque modèle et test: données pour tester le modèle le plus performant
x_train, x_val_test,y_train, y_val_test = train_test_split(x,y, test_size=0.2, random_state= 42) #80% -----20%
x_val, x_test,y_val, y_test = train_test_split(x,y, test_size=0.5, random_state= 42)# 10% -----10%

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
def conf_matr_func(model):
  # y_pred:  prédictions du modèle sur les données validation
  y_pred = model.predict(x_val)
  # Confusion matrix
  cnf_matr = confusion_matrix(y_val, y_pred, labels=[0,1])

  # Utiliser ConfusionMatrixDisplay pour visualiser la matrice de confusion
  disp = ConfusionMatrixDisplay(confusion_matrix=cnf_matr,
                                display_labels=['Pas de Depôt(0)','Depôt(1)'])
  disp.plot() # Afficher la matrice de confusion
  plt.title('Matrice de confusion') # Définir le titre
  plt.show() # Afficher la figure

  # Importer ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
def heatmap_conf_matr(model):

  # y_pred:  prédictions du modèle sur les données validation
  y_pred = model.predict(x_val)
  # Confusion matrix
  cnf_matr = confusion_matrix(y_val, y_pred, labels=[0,1])

  # Utiliser ConfusionMatrixDisplay pour visualiser la matrice de confusion
  disp = ConfusionMatrixDisplay(confusion_matrix=cnf_matr,
                                display_labels=['Pas de Depôt(0)','Depôt(1)'])
  disp.plot() # Afficher la matrice de confusion
  plt.title('Matrice de confusion') # Définir le titre
  plt.show() # Afficher la figure

  from pandas._libs.tslibs.offsets import Micro
# fonction d'evaluation
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
def evaluation(model):
  y_pred = model.predict(x_val)
  acc = accuracy_score(y_val, y_pred)
  f1 = f1_score(y_val, y_pred, average='micro')
  prec = precision_score(y_val, y_pred, average='micro')
  rec = recall_score(y_val, y_pred, average='micro')
  return acc, f1,prec, rec