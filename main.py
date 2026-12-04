import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from Data import preparer_donnees, afficher_exemples, ajouter_biais, one_hot
from Reg_logistique import RegressionLogistique

X_train, X_test, y_train, y_test = preparer_donnees()
afficher_exemples()


print("Comparaison avec sklearn")

debut = time.time()
notre_modele = RegressionLogistique(learning_rate=0.01, max_iterations=1000)
notre_modele.entrainer(X_train, y_train)
temps_notre = time.time() - debut

debut = time.time()
modele_sklearn = LogisticRegression(C=np.inf, max_iter=1000)
modele_sklearn.fit(X_train, y_train)
temps_sklearn = time.time() - debut

pred_notre = notre_modele.predire(X_test)
pred_sklearn = modele_sklearn.predict(X_test)

print("Notre modele : precision test =", accuracy_score(y_test, pred_notre), "temps =", temps_notre)
print("sklearn : precision test =", accuracy_score(y_test, pred_sklearn), "temps =", temps_sklearn)
print("Predictions identiques :", np.mean(pred_notre == pred_sklearn))
print(classification_report(y_test, pred_notre))
print(confusion_matrix(y_test, pred_notre))

ConfusionMatrixDisplay.from_predictions(y_test, pred_notre)
plt.title("Matrice de confusion de notre modele")
plt.xlabel("Classe predite")
plt.ylabel("Vraie classe")
plt.savefig("figures/matrice_confusion.png")
plt.show()


print("Influence du pas")

liste_pas = [0.1, 0.01, 0.001, 0.0001]
plt.figure()
for pas in liste_pas:
    modele = RegressionLogistique(learning_rate=pas, max_iterations=1000)
    modele.entrainer(X_train, y_train)
    print("pas =", pas, "precision test =", np.mean(modele.predire(X_test) == y_test))
    plt.plot(modele.historique, label="pas = " + str(pas))
plt.ylim(0, 3500)
plt.xlabel("Iterations")
plt.ylabel("Erreur")
plt.title("Evolution de l'erreur selon le pas")
plt.legend()
plt.savefig("figures/influence_pas.png")
plt.show()


print("Influence du nombre d'iterations")

liste_iterations = [10, 50, 100, 200, 500, 1000, 2000, 5000]
precisions_train = []
precisions_test = []
for nb in liste_iterations:
    modele = RegressionLogistique(learning_rate=0.01, max_iterations=nb)
    modele.entrainer(X_train, y_train)
    precision_train = np.mean(modele.predire(X_train) == y_train)
    precision_test = np.mean(modele.predire(X_test) == y_test)
    precisions_train.append(precision_train)
    precisions_test.append(precision_test)
    print(nb, "iterations : train =", precision_train, "test =", precision_test)

plt.figure()
plt.plot(precisions_train, "o-", label="train")
plt.plot(precisions_test, "o-", label="test")
plt.xticks(range(len(liste_iterations)), liste_iterations)
plt.xlabel("Nombre d'iterations")
plt.ylabel("Precision")
plt.title("Precision selon le nombre d'iterations")
plt.legend()
plt.savefig("figures/influence_iterations.png")
plt.show()


print("Min-max ou standardisation")

plt.figure()
for methode in ["minmax", "standard"]:
    X_train_m, X_test_m, y_train_m, y_test_m = preparer_donnees(methode)
    modele = RegressionLogistique(learning_rate=0.01, max_iterations=1000)
    modele.entrainer(X_train_m, y_train_m)
    print(methode, "precision test =", np.mean(modele.predire(X_test_m) == y_test_m))
    plt.plot(modele.historique, label=methode)
plt.ylim(0, 500)
plt.xlabel("Iterations")
plt.ylabel("Erreur")
plt.title("Min-max ou standardisation")
plt.legend()
plt.savefig("figures/minmax_standard.png")
plt.show()


print("Coefficients appris")

plt.figure(figsize=(10, 4))
for c in range(10):
    coefficients = notre_modele.Theta[c, 1:].reshape(8, 8)
    plt.subplot(2, 5, c + 1)
    plt.imshow(coefficients, cmap="gray")
    plt.title("Chiffre " + str(c))
    plt.axis("off")
plt.savefig("figures/coefficients.png")
plt.show()


print("Images mal classees")

erreurs = []
for i in range(len(y_test)):
    if pred_notre[i] != y_test[i]:
        erreurs.append(i)
print("Nombre d'erreurs :", len(erreurs))

plt.figure(figsize=(10, 4))
for k in range(len(erreurs)):
    i = erreurs[k]
    plt.subplot(2, 6, k + 1)
    plt.imshow(X_test[i].reshape(8, 8), cmap="gray")
    plt.title(str(y_test[i]) + " -> " + str(pred_notre[i]))
    plt.axis("off")
plt.suptitle("vraie classe → classe prédite")
plt.savefig("figures/erreurs.png")
plt.show()


print("Regularisation ridge")

liste_lambda = [0, 0.1, 0.3, 1, 3, 10]
precisions_train = []
precisions_test = []
for lam in liste_lambda:
    modele = RegressionLogistique(learning_rate=0.001, max_iterations=10000, lambda_ridge=lam)
    modele.entrainer(X_train, y_train)
    precision_train = np.mean(modele.predire(X_train) == y_train)
    precision_test = np.mean(modele.predire(X_test) == y_test)
    precisions_train.append(precision_train)
    precisions_test.append(precision_test)
    print("lambda =", lam, ": train =", precision_train, "test =", precision_test, "norme de Theta =", np.linalg.norm(modele.Theta))

plt.figure()
plt.plot(precisions_train, "o-", label="train")
plt.plot(precisions_test, "o-", label="test")
plt.xticks(range(len(liste_lambda)), liste_lambda)
plt.xlabel("lambda")
plt.ylabel("Precision")
plt.title("Influence de la regularisation ridge")
plt.legend()
plt.savefig("figures/regularisation.png")
plt.show()


print("Regression lineaire")

X_train_b = ajouter_biais(X_train)
X_test_b = ajouter_biais(X_test)
Y_train = one_hot(y_train)

print("Rang de X^T X :", np.linalg.matrix_rank(X_train_b.T @ X_train_b), "sur", X_train_b.shape[1])

Theta_lineaire = np.linalg.pinv(X_train_b.T @ X_train_b) @ X_train_b.T @ Y_train

pred_train_lineaire = np.argmax(X_train_b @ Theta_lineaire, axis=1)
pred_lineaire = np.argmax(X_test_b @ Theta_lineaire, axis=1)
precision_lineaire = np.mean(pred_lineaire == y_test)
print("Regression lineaire : train =", np.mean(pred_train_lineaire == y_train), "test =", precision_lineaire)

noms_methodes = ["Regression lineaire", "Notre reg. logistique", "sklearn"]
precisions_methodes = [precision_lineaire, np.mean(pred_notre == y_test), np.mean(pred_sklearn == y_test)]

plt.figure()
plt.bar(noms_methodes, precisions_methodes)
plt.ylim(0.9, 1)
plt.ylabel("Precision test")
plt.title("Comparaison des methodes")
plt.savefig("figures/comparaison_methodes.png")
plt.show()