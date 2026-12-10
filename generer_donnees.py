import random
import csv

# Nombre moyen de personnes selon l'heure, en semaine
moyenne_par_heure = {
    8: 25, 9: 15, 10: 12, 11: 10, 12: 18,
    13: 20, 14: 10, 15: 10, 16: 15, 17: 30, 18: 50,
    19: 55, 20: 40, 21: 25, 22: 12
}

with open("frequentation.csv", "w", newline="", encoding="utf-8") as f:
    ecrivain = csv.writer(f)
    ecrivain.writerow(["jour", "heure", "personnes"])

    for semaine in range(26):
        for jour in range(7):
            for heure in range(8, 22):
                personnes = moyenne_par_heure[heure]
                if jour == 5:
                    personnes = personnes * 0.7 #pour le samedi, on réduit de 30%
                if jour == 6:
                    personnes = personnes * 0.5 #pour le dimanche, on réduit de 50%
                personnes = personnes + random.randint(-5, 5) #ajout d'une variation aléatoire de -5 à +5 personnes
                personnes = max(0, round(personnes))
                ecrivain.writerow([jour, heure, personnes])

print("Fichier frequentation.csv créé !")