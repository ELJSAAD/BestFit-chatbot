import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
import joblib

# 1. Charger les exemples
donnees = pd.read_csv("intentions.csv")
X = donnees["phrase"]
y = donnees["intention"]

# 2. Créer le modèle : texte -> nombres -> classification
modele = make_pipeline(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
    LogisticRegression(max_iter=1000)
)

# 3. Évaluer avec la validation croisée
scores = cross_val_score(modele, X, y, cv=5)
print("Précision moyenne :", round(scores.mean() * 100), "%")

# 4. Entraîner sur toutes les données et enregistrer
modele.fit(X, y)
joblib.dump(modele, "modele_intentions.pkl")
print("Modèle enregistré dans modele_intentions.pkl")

# 5. Petit test
phrases_test = ["c'est combien par mois ?", "y a du monde à 19h ?", "je veux réserver le yoga"]
for phrase in phrases_test:
    print(phrase, "->", modele.predict([phrase])[0])