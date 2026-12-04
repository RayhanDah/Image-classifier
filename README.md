# Classifieur d'images : régression logistique multi-classes

Projet Computer-Vision, ENSISA 2A IR.
BOUCHEHIT Adnane, DAHMANI Rayhan, PREVOT Valentin, ZEKARI Adam.

Classification des chiffres manuscrits du jeu Digits (1 797 images 8x8) par une
régression logistique multi-classes codée à la main et entraînée par descente de
gradient, puis comparée à `LogisticRegression` de scikit-learn.

## Poster du projet

![Poster du projet](poster.png)


## Fichiers

- `Data.py` : chargement, normalisation, découpage train/test, one-hot
- `my_descent.py` : descente de gradient
- `Reg_logistique.py` : modèle (softmax, erreur, gradient, prédiction, option ridge)
- `main.py` : expériences et figures
- `figures/` : figures générées

## Résultats

- Notre modèle : 96,9 % de précision sur le test (360 images)
- scikit-learn : 96,1 % sur le même découpage
- Régression linéaire : 93,9 %
