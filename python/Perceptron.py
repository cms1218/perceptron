import numpy as np

# Create perceptron class
class Perceptron:
    #initialize with parameters eta(learning rate), n_iter(iterator over training dataset), and random_state
    def __init__(self, eta = .01, n_iter = 50, random_state = 1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    # X : Training Vectors, Y : Target Values
    def fit(self, X, y):
        random = np.random.RandomState(self.random_state)
        
        self.weight = random.normal(loc=0.0, scale=0.01, size=X.shape[1])
        self.bias = np.float64(0.)
        self.errors = []

        for i in range(self.n_iter):
            error = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.weight += update * xi
                self.bias += update

                if update != 0:
                    error += 1
            self.errors.append(error)
        return self
    
    def net_input(self, X):
        return np.dot(X, self.weight) + self.bias
    
    def predict(self, X):
        return np.where(self.net_input(X) >= 0.0, 1, 0)