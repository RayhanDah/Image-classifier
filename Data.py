import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def charger_digits():
    digits = load_digits()
    X = digits.data
    y = digits.target
    return X, y

def normaliser(X):
    return X / 16

def standardiser(X_train, X_test):
    moyenne = np.mean(X_train, axis=0)
    ecart_type = np.std(X_train, axis=0)
    for j in range(len(ecart_type)):
        if ecart_type[j] == 0:
            ecart_type[j] = 1
    X_train = (X_train - moyenne) / ecart_type
    X_test = (X_test - moyenne) / ecart_type
    return X_train, X_test

def ajouter_biais(X):
    colonne_de_uns = np.ones((len(X), 1))
    return np.hstack((colonne_de_uns, X))

def one_hot(y):
    Y = np.zeros((len(y), 10))
    for i in range(len(y)):
        Y[i, y[i]] = 1
    return Y

def preparer_donnees(methode="minmax"):
    X, y = charger_digits()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    if methode == "minmax":
        X_train = normaliser(X_train)
        X_test = normaliser(X_test)
    else:
        X_train, X_test = standardiser(X_train, X_test)
    return X_train, X_test, y_train, y_test

def afficher_exemples():
    digits = load_digits()
    plt.figure(figsize=(12, 2))
    for i in range(10):
        plt.subplot(1, 10, i + 1)
        plt.imshow(digits.images[i], cmap="gray")
        plt.title(digits.target[i])
        plt.axis("off")
    plt.savefig("figures/exemples.png")
    plt.show()