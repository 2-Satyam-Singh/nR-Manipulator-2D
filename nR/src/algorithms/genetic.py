from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from ..models.network import MLP, parameters_to_vector, vector_to_parameters

@dataclass
class GAConfig:
    population: int
    elite_frac: float
    mutation_std: float
    episodes_per_agent: int

class GATrainer:
    """Simple genetic algorithm that evolves the SAME NN weights used by DQN.
    Evaluation logs every step into CSV; rendering optionally enabled via env.render().
    """
    def __init__(self, cfg: GAConfig, device, csv_logger):
        self.cfg = cfg
        self.device = device
        self.csv = csv_logger
        self.obs_dim = None
        self.n_actions = None
        self.template = None
        self.param_dim = None
    def build(self, obs_dim: int, n_actions: int):
        self.obs_dim, self.n_actions = obs_dim, n_actions
        self.template = MLP(obs_dim, n_actions).to(self.device)
        with torch.no_grad():
            self.param_dim = parameters_to_vector(self.template).numel()
    def init_population(self, base_vec: torch.Tensor|None=None):
        pop = []
        for _ in range(self.cfg.population):
            if base_vec is None:
                v = torch.randn(self.param_dim, device=self.device) * 0.02
            else:
                v = base_vec.clone() + torch.randn_like(base_vec) * self.cfg.mutation_std
            pop.append(v)
        return pop
    @torch.no_grad()
    def policy_action(self, net: nn.Module, state_np: np.ndarray) -> int:
        s = torch.tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = net(s)
        return int(torch.argmax(logits, dim=1).item())
    def eval_agent(self, weights: torch.Tensor, env, epoch: int) -> float:
        net = MLP(self.obs_dim, self.n_actions).to(self.device)
        vector_to_parameters(weights, net)
        total = 0.0
        for _ in range(self.cfg.episodes_per_agent):
            s = env.reset()
            done, steps = False, 0
            while not done and steps < env.episode_len:
                a_idx = self.policy_action(net, s)
                ns, r, done, _ = env.step(a_idx)
                action_vec = env.codebook[a_idx] * env.step_gain
                self.csv.log(epoch, steps, 'ga', s, a_idx, action_vec, r, ns, done)
                env.render()
                total += r
                s = ns; steps += 1
        return total / self.cfg.episodes_per_agent
    def evolve(self, population, fitness):
        elite_k = max(1, int(self.cfg.elite_frac * len(population)))
        idxs = np.argsort(fitness)[::-1]
        elites = [population[i].clone() for i in idxs[:elite_k]]
        new_pop = elites.copy()
        while len(new_pop) < len(population):
            parent = elites[np.random.randint(0, elite_k)]
            child = parent + torch.randn_like(parent) * self.cfg.mutation_std
            new_pop.append(child)
        return new_pop, elites[0], float(np.max(fitness))
    def train_epoch(self, env, epoch: int, base_net: nn.Module|None):
        base = None
        if base_net is not None:
            base = parameters_to_vector(base_net).detach()
        population = self.init_population(base)
        fitness = []
        for vec in population:
            f = self.eval_agent(vec, env, epoch)
            fitness.append(f)
        population, best_vec, best_f = self.evolve(population, np.array(fitness))
        return best_vec.detach(), best_f