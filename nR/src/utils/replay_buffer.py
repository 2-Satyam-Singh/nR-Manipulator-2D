import numpy as np

class ReplayBuffer:
    """Standard cyclic replay buffer for DQN."""
    def __init__(self, capacity: int):
        self.cap = capacity
        self.buf = []
        self.pos = 0
    def __len__(self):
        return len(self.buf)
    def add(self, s, a, r, ns, d):
        item = (s.copy(), int(a), float(r), ns.copy(), bool(d))
        if len(self.buf) < self.cap:
            self.buf.append(item)
        else:
            self.buf[self.pos] = item
        self.pos = (self.pos + 1) % self.cap
    def sample(self, batch: int):
        if len(self.buf) < batch:
            raise ValueError("Not enough samples in buffer yet")
        idxs = np.random.randint(0, len(self.buf), size=batch)
        s,a,r,ns,d = zip(*[self.buf[i] for i in idxs])
        return (np.array(s, dtype=np.float32), np.array(a), np.array(r, dtype=np.float32),
                np.array(ns, dtype=np.float32), np.array(d, dtype=np.float32))