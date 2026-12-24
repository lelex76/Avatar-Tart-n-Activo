import numpy as np

class OnlineSupervised:
    def __init__(self, n_features=3, n_classes=10, lr=0.05):
        self.W = np.zeros((n_features, n_classes), dtype=float)
        self.b = np.zeros(n_classes, dtype=float)
        self.lr = lr
        self.n_classes = n_classes

    def predict_proba(self, x):
        logits = x @ self.W + self.b
        logits -= logits.max()
        exp = np.exp(logits)
        return exp / (exp.sum() + 1e-12)

    def update(self, x, label, reward=1.0):
        p = self.predict_proba(x)
        grad = p.copy()
        grad[label] -= 1.0
        self.W -= self.lr * np.outer(x, grad) * reward
        self.b -= self.lr * grad * reward
