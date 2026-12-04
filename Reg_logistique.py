import numpy as np
from Data import ajouter_biais, one_hot
from my_descent import GradientDescent

def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    exponentielles = np.exp(Z)
    return exponentielles / np.sum(exponentielles, axis=1, keepdims=True)

class RegressionLogistique:
    def __init__(self, learning_rate=0.01, max_iterations=1000, epsilon=1e-6, lambda_ridge=0):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.epsilon = epsilon
        self.lambda_ridge = lambda_ridge
        self.Theta = None
        self.nb_it = 0
        self.historique = []

    def probabilites(self, X, Theta):
        return softmax(X @ Theta.T)

    def erreur(self, X, Y, Theta):
        P = self.probabilites(X, Theta)
        return -np.sum(Y * np.log(P + 1e-15)) + self.lambda_ridge * np.sum(Theta ** 2)

    def gradient(self, Theta):
        P = self.probabilites(self.X, Theta)
        self.historique.append(-np.sum(self.Y * np.log(P + 1e-15)) + self.lambda_ridge * np.sum(Theta ** 2))
        return (P - self.Y).T @ self.X + 2 * self.lambda_ridge * Theta

    def entrainer(self, X, y):
        self.X = ajouter_biais(X)
        self.Y = one_hot(y)
        self.historique = []
        Theta_initial = np.zeros((10, self.X.shape[1]))
        descente = GradientDescent(self.gradient, self.learning_rate, self.max_iterations, self.epsilon)
        self.Theta, self.nb_it = descente.descent(Theta_initial)

    def predire(self, X):
        P = self.probabilites(ajouter_biais(X), self.Theta)
        return np.argmax(P, axis=1)