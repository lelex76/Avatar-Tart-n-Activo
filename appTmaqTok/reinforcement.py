import numpy as np

class ContextualBandit:
    def __init__(self, n_states=3, n_actions=4, alpha=0.15, epsilon=0.12):
        self.Q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.epsilon = epsilon
        self.n_actions = n_actions

    def choose(self, state_idx):
        if np.random.random() < self.epsilon:
            return int(np.random.randint(self.n_actions))
        return int(np.argmax(self.Q[state_idx]))

    def update(self, state_idx, action, reward):
        self.Q[state_idx, action] += self.alpha * (reward - self.Q[state_idx, action])
        self.epsilon = max(0.04, self.epsilon * 0.9995)
