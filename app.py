# ========== PARTIE 1 : outils et chargement ==========
import streamlit as st
from google import genai
from google.genai import types
import pandas as pd
import numpy as np
import joblib
import csv
import altair as alt
from datetime import datetime
import os
st.set_page_config(page_title="BEST FIT Assistant", page_icon="💪", layout="centered")


@st.cache_resource
def charger_modeles():
    modele_affluence, colonnes = joblib.load("modele_affluence.pkl")
    modele_intentions = joblib.load("modele_intentions.pkl")
    return modele_affluence, colonnes, modele_intentions


modele_affluence, colonnes, modele_intentions = charger_modeles()

with open("infos_salle.txt", encoding="utf-8") as f:
    infos = f.read()

jours = {"lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3,
         "vendredi": 4, "samedi": 5, "dimanche": 6}
ouverture = {0: (6, 22), 1: (6, 22), 2: (6, 22), 3: (6, 22), 4: (6, 22),
             5: (8, 19), 6: (9, 13)}


# ========== PARTIE 2 : la régression linéaire ==========
def calculer_personnes(numero, heure):
    """Calcule le nombre de personnes prévu (utilisé par l'outil et le graphique)."""
    if numero < 5:
        type_jour = "semaine"
    elif numero == 5:
        type_jour = "samedi"
    else:
        type_jour = "dimanche"
    ligne = pd.DataFrame([{
        "jour": str(numero),
        "mois": str(datetime.now().month),
        "type_heure": f"{type_jour}_{heure}"
    }])
    ligne = pd.get_dummies(ligne).reindex(columns=colonnes, fill_value=0)
    return max(0, round(np.expm1(modele_affluence.predict(ligne)[0])))


def predire_affluence(jour: str, heure: int) -> str:
    """Prédit le nombre de personnes dans la salle à un jour et une heure donnés (mois actuel).

    Args:
        jour: jour de la semaine en français (lundi, mardi, ..., dimanche)
        heure: heure de la journée (par exemple 18 pour 18h)
    """
    numero = jours.get(jour.lower())
    if numero is None:
        return "Jour inconnu."
    debut, fin = ouverture[numero]
    if heure < debut or heure > fin:
        return f"La salle est fermée le {jour} à {heure}h."
    return f"Environ {calculer_personnes(numero, heure)} personnes prévues le {jour} à {heure}h."


# ========== PARTIE 3 : la réservation ==========
def reserver_cours(nom: str, telephone: str, cours: str, jour: str) -> str:
    """Enregistre la réservation d'un client pour un cours collectif.

    Args:
        nom: nom complet du client
        telephone: numéro de téléphone du client
        cours: nom du cours (Zumba, Yoga ou Body Pump)
        jour: jour du cours (par exemple lundi)
    """
    with open("reservations.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(), nom, telephone, cours, jour])
    return f"Réservation enregistrée pour {nom} : {cours} le {jour}."


# ========== PARTIE 4 : le LLM (créé une seule fois par visiteur) ==========
instructions = f"""
Tu es l'assistant de la salle de sport BEST FIT Casablanca.
Tu réponds de façon courte, gentille et claire (3 phrases maximum).
Tu réponds dans la langue du client (français, darija ou anglais).
Tu utilises UNIQUEMENT les informations ci-dessous et les résultats de tes outils.
Si l'information n'y est pas, dis que tu ne sais pas et donne le numéro de l'accueil.
N'invente jamais un prix, un horaire ou un nombre de personnes.

Si le client demande s'il y a du monde, utilise l'outil predire_affluence.
Si c'est plein, propose une autre heure plus calme (vérifie avec l'outil).
Pour une réservation : demande le nom, le téléphone, le cours et le jour,
vérifie que le cours existe ce jour-là, puis utilise l'outil reserver_cours.

INFORMATIONS DE LA SALLE :
{infos}
"""

if "chat" not in st.session_state:
    try:
        cle = st.secrets["GEMINI_API_KEY"]
    except Exception:
        cle = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=cle)
    st.session_state.chat = client.chats.create(
        model="gemini-3.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=instructions,
            tools=[predire_affluence, reserver_cours]
        )
    )
    st.session_state.messages = [
        {"role": "assistant", "texte": "Bonjour ! Je suis l'assistant de BEST FIT Casablanca 👋 Prix, horaires, cours, affluence ou réservation : posez-moi votre question."}
    ]


# ========== PARTIE 5 : le style (CSS) ==========
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 760px;}

.banniere {
    background: linear-gradient(135deg, #FF6B2C 0%, #FF3D6E 100%);
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 18px;
}
.banniere h1 {color: white; font-size: 1.9rem; margin: 0; padding: 0;}
.banniere p {color: rgba(255,255,255,0.9); margin: 4px 0 0 0;}

.badge {
    display: inline-block;
    background: rgba(255,107,44,0.15);
    color: #FF8A57;
    border: 1px solid rgba(255,107,44,0.4);
    border-radius: 999px;
    padding: 1px 10px;
    font-size: 0.75rem;
}

.carte {
    background: #22262F;
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    font-size: 0.9rem;
}
.carte b {color: #FF8A57;}

div.stButton > button {
    border-radius: 999px;
    border: 1px solid #FF6B2C;
    background: transparent;
    width: 100%;
}
div.stButton > button:hover {background: #FF6B2C; color: white;}
</style>
""", unsafe_allow_html=True)


# ========== PARTIE 6 : la barre latérale ==========
with st.sidebar:
    st.markdown("## 💪 BEST FIT Casablanca")
    st.markdown("""
    <div class="carte">🕐 <b>Horaires</b><br>Lun–Ven : 6h–23h<br>Samedi : 8h–20h<br>Dimanche : 9h–14h</div>
    <div class="carte">📞 <b>Accueil</b><br>06 00 00 00 00</div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Affluence prévue")
    jour_choisi = st.selectbox("Jour", list(jours.keys()), label_visibility="collapsed")
    numero = jours[jour_choisi]
    debut, fin = ouverture[numero]
    heures = list(range(debut, fin + 1))
    tableau = pd.DataFrame({
        "Heure": [f"{h}h" for h in heures],
        "Personnes": [calculer_personnes(numero, h) for h in heures]
    })
    tableau["Niveau"] = pd.cut(tableau["Personnes"], bins=[-1, 20, 40, 1000],
                               labels=["Calme", "Moyen", "Plein"])

    graphique = alt.Chart(tableau).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Heure", sort=None, title=None),
        y=alt.Y("Personnes", title=None),
        color=alt.Color("Niveau",
                        scale=alt.Scale(domain=["Calme", "Moyen", "Plein"],
                                        range=["#2ECC71", "#F5B041", "#FF3D6E"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Heure", "Personnes"]
    ).properties(height=230)
    st.altair_chart(graphique, width="stretch")

    plus_calme = tableau.loc[tableau["Personnes"].idxmin(), "Heure"]
    st.success(f"Heure la plus calme : **{plus_calme}**")


# ========== PARTIE 7 : traiter un message ==========
def traiter_message(message):
    probabilites = modele_intentions.predict_proba([message])[0]
    meilleure = probabilites.argmax()
    intention = modele_intentions.classes_[meilleure]
    confiance = round(probabilites[meilleure] * 100)

    with open("questions.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(), message, intention, confiance])

    st.session_state.messages.append(
        {"role": "user", "texte": message, "intention": f"{intention} · {confiance} %"})

    try:
        texte = st.session_state.chat.send_message(message).text
    except Exception:
        texte = "Désolé, petit problème technique 🙏 Réessayez dans un instant."
    st.session_state.messages.append({"role": "assistant", "texte": texte})


# ========== PARTIE 8 : la page principale ==========
st.markdown("""
<div class="banniere">
    <h1>💪 BEST FIT Assistant</h1>
    <p>Votre coach virtuel, disponible 24h/24 — en français, darija ou anglais</p>
</div>
""", unsafe_allow_html=True)

# Boutons de questions rapides
suggestions = {
    "💰 Les prix": "Quels sont les prix des abonnements ?",
    "🕐 Horaires": "Quels sont vos horaires ?",
    "📊 Y a du monde ?": "Est-ce qu'il y a du monde ce soir à 19h ?",
    "📅 Réserver": "Je veux réserver un cours",
}
colonnes_boutons = st.columns(len(suggestions))
for colonne, (titre, question) in zip(colonnes_boutons, suggestions.items()):
    if colonne.button(titre):
        with st.spinner("L'assistant écrit..."):
            traiter_message(question)

# Afficher la conversation
avatars = {"user": "🙂", "assistant": "💪"}
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=avatars[m["role"]]):
        st.write(m["texte"])
        if "intention" in m:
            st.markdown(f'<span class="badge">🧠 {m["intention"]}</span>', unsafe_allow_html=True)

# Zone pour écrire
message = st.chat_input("Écrivez votre message...")
if message:
    with st.spinner("L'assistant écrit..."):
        traiter_message(message)
    st.rerun()