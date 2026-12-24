import numpy as np

class UnsupervisedTopology:
    def __init__(self, max_nodes=90, learning_rate=0.035, insert_every=5):
        self.max_nodes = max_nodes
        self.learning_rate = learning_rate
        self.insert_every = insert_every
        self.nodes = []
        self.edges = {}
        self.node_hits = []
        self.learn_count = 0

    def init_from_latent(self, latent, n_init=10):
        idx = np.linspace(0, len(latent) - 1, min(n_init, len(latent))).astype(int)
        self.nodes = [latent[i].copy() for i in idx]
        self.node_hits = [0] * len(self.nodes)
        self.edges = {}
        for i in range(len(self.nodes) - 1):
            self.edges[(i, i + 1)] = 0
        self.learn_count = 0

    def learn(self, target):
        self.learn_count += 1
        distances = [np.linalg.norm(n - target) for n in self.nodes]
        order = np.argsort(distances)
        winner = int(order[0])
        second = int(order[1]) if len(order) > 1 else winner
        self.nodes[winner] += self.learning_rate * (target - self.nodes[winner])
        self.node_hits[winner] += 1
        for key in list(self.edges):
            if winner in key:
                self.edges[key] += 1
        for key in list(self.edges):
            if winner in key and self.edges[key] > 65:
                del self.edges[key]
        refreshed = (min(winner, second), max(winner, second))
        self.edges[refreshed] = 0
        if self.learn_count % self.insert_every == 0 and len(self.nodes) < self.max_nodes:
            farthest = int(np.argmax([np.linalg.norm(n - target) for n in self.nodes]))
            new_index = len(self.nodes)
            new_node = self.nodes[farthest] * 0.55 + target * 0.45
            self.nodes.append(new_node)
            self.node_hits.append(0)
            self.edges[(min(farthest, new_index), max(farthest, new_index))] = 0
            self.edges[(min(winner, new_index), max(winner, new_index))] = 0
        return winner
