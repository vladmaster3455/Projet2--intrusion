# Projet 2 - Intrusion Log Lab

Pipeline NLP pour classifier des logs de securite a partir du texte.

## Ce qui est implemente
- Chargement CSV via pandas (colonnes category, log)
- Pretraitement NLP simple: minuscule + suppression ponctuation + nettoyage de patterns
- Vectorisation TF-IDF
- Entrainement MultinomialNB
- Rapport de classification (accuracy, precision, recall, f1)
- Prediction sur une nouvelle ligne de log brute

## Jeu de donnees
Fichier de travail different: data/logs_lab.csv
Classes: auth-failure, normal-access, port-scan, malware-alert

## Lancement
- python3 -m venv .venv
- source .venv/bin/activate
- pip install -r requirements.txt
- python main.py

## Tester une nouvelle ligne
- python main.py --test-log "failed password for admin from 201.40.11.2"

## Fichiers de sortie
- artifacts/log_nb.joblib
- artifacts/metrics.json
# Projet2--intrusion
