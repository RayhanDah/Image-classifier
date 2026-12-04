import numpy as np

class GradientDescent:

    def __init__(self, gradient, learning_rate=0.01, max_iterations=1000, epsilon=1e-6):
        self.gradient = gradient
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.epsilon = epsilon
        self.nb_it = 0

    def descent(self, initial_point):
        current_point = initial_point
        for i in range(self.max_iterations):
            current_gradient = self.gradient(current_point)
            if np.linalg.norm(current_gradient) < self.epsilon:
                break
            current_point = self.update(current_point, current_gradient)
            self.nb_it += 1
        return current_point, self.nb_it

    def update(self, point, gradient_value):
        point = point - self.learning_rate * gradient_value
        return point