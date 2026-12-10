import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 1. Charger les données
donnees = pd.read_csv("frequentation.csv")

# 2. Préparer les entrées (X) et la réponse à prédire (y)
X = pd.get_dummies(donnees[["jour", "heure"]].astype(str))
y = donnees["personnes"]

# 3. Séparer : 80 % pour apprendre, 20 % pour tester
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Créer et entraîner le modèle
modele = LinearRegression()
modele.fit(X_train, y_train)

# 5. Évaluer le modèle sur les données de test
predictions = modele.predict(X_test)
print("Erreur moyenne :", round(mean_absolute_error(y_test, predictions), 1), "personnes")
print("Score R2 :", round(r2_score(y_test, predictions), 2))

# 6. Enregistrer le modèle
joblib.dump((modele, list(X.columns)), "modele_affluence.pkl")
print("Modèle enregistré dans modele_affluence.pkl")
