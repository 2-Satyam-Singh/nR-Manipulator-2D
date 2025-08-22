from dataclasses import dataclass
import random
import numpy as np
import torch
from torch import nn
from ..utils.replay_buffer import ReplayBuffer
from ..models.network import MLP

@dataclass
class DQNConfig:
    gamma: float
    lr: float
    buffer_size: int
    batch_size: int
    start_steps: int
    train_every: int
    target_update_every: int
    eps_start: float
    eps_end: float
    eps_decay_steps: int

class DQNTrainer:
    """Discrete DQN over the env's codebook actions. Logs every interaction via CSV."""
    def __init__(self, cfg: DQNConfig, device, csv_logger):
        self.cfg = cfg
        self.device = device
        self.csv = csv_logger
        self.rb = ReplayBuffer(cfg.buffer_size)
        self.steps = 0
        self.eps = cfg.eps_start
        self.qnet: nn.Module | None = None
        self.qtarget: nn.Module | None = None
        self.opt: torch.optim.Optimizer | None = None
    def build(self, obs_dim: int, n_actions: int):
        self.qnet = MLP(obs_dim, n_actions).to(self.device)
        self.qtarget = MLP(obs_dim, n_actions).to(self.device)
        self.qtarget.load_state_dict(self.qnet.state_dict())
        self.opt = torch.optim.Adam(self.qnet.parameters(), lr=float(self.cfg.lr))
    # ε schedule
    def _epsilon(self):
        frac = min(1.0, self.steps / max(1, self.cfg.eps_decay_steps))
        self.eps = self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)
        return self.eps
    def act(self, state_np: np.ndarray) -> int:
        self.steps += 1
        if self.steps < self.cfg.start_steps or random.random() < self._epsilon():
            return random.randrange(self.qnet.net[-1].out_features)
        with torch.no_grad():
            s = torch.tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.qnet(s)
            return int(torch.argmax(q, dim=1).item())
    def _learn_step(self):
        if len(self.rb) < self.cfg.batch_size:
            return None
        s,a,r,ns,d = self.rb.sample(self.cfg.batch_size)
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        ns = torch.tensor(ns, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)

        q = self.qnet(s).gather(1, a.view(-1,1)).squeeze(1)
        with torch.no_grad():
            target = r + self.cfg.gamma * (1.0 - d) * self.qtarget(ns).max(1).values
        loss = torch.nn.functional.mse_loss(q, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        if self.steps % self.cfg.target_update_every == 0:
            self.qtarget.load_state_dict(self.qnet.state_dict())
        return float(loss.item())
    def train_epoch(self, env, epoch: int, max_steps: int):
        state = env.reset()
        total, t = 0.0, 0
        while t < max_steps:
            a_idx = self.act(state)
            next_state, reward, done, _ = env.step(a_idx)
            # CSV logging
            action_vec = env.codebook[a_idx] * env.step_gain
            self.csv.log(epoch, self.steps, 'dqn', state, a_idx, action_vec, reward, next_state, done)
            # Replay
            self.rb.add(state, a_idx, reward, next_state, done)
            if self.steps > self.cfg.start_steps and (self.steps % self.cfg.train_every == 0):
                self._learn_step()
            # Render (optional)
            env.render()
            total += reward; t += 1
            state = next_state
            if done:
                state = env.reset()
        return total / max(1, t)