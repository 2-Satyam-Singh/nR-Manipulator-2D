import os
from pathlib import Path
import yaml
import numpy as np
import torch
from ..utils.csv_logger import CSVLogger
from ..models.network import vector_to_parameters
from ..algorithms.dqn import DQNTrainer, DQNConfig
from ..algorithms.genetic import GATrainer, GAConfig
from ..envs.reacher_n_link import ReacherNRKinematicEnv, RenderConfig

class Runner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        # seeds
        seed = cfg.get('seed', 42)
        np.random.seed(seed); torch.manual_seed(seed)
        self.device = torch.device(cfg.get('device', 'cpu'))
        # render config
        r = cfg.get('render', {})
        self.render_cfg = RenderConfig(
            enabled=bool(r.get('enabled', False)),
            every_n_steps=int(r.get('every_n_steps', 1)),
            block_on_show=bool(r.get('block_on_show', False)),
        )
        # env
        self.env = ReacherNRKinematicEnv(cfg['env'], cfg['reward'], self.render_cfg)
        obs_dim = self.env._obs().shape[0]
        n_actions = self.env.action_dim()
        # csv
        self.save_dir = Path(cfg.get('save_dir', 'runs/default'))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.csv = CSVLogger(cfg.get('csv_log', str(self.save_dir/ 'training_log.csv')))
        # dqn
        d = cfg['dqn']
        self.dqn = DQNTrainer(DQNConfig(**d), self.device, self.csv)
        self.dqn.build(obs_dim, n_actions)
        # ga
        g = cfg['ga']
        self.ga = GATrainer(GAConfig(**g), self.device, self.csv)
        self.ga.build(obs_dim, n_actions)
        # shared model = dqn.qnet
        self.shared = self.dqn.qnet

    def save_shared(self, name: str):
        path = self.save_dir / name
        torch.save(self.shared.state_dict(), path)
        return str(path)

    def _sync_from_ga(self, best_vec: torch.Tensor):
        vector_to_parameters(best_vec.to(self.device), self.shared)

    def run(self):
        mode = self.cfg.get('algorithm', 'hybrid')
        total_epochs = int(self.cfg.get('total_epochs', 4))
        schedule = self.cfg.get('schedule', [])

        if mode == 'dqn':
            avg = self.dqn.train_epoch(self.env, epoch=0, max_steps=schedule[0]['steps_per_epoch'])
            self.save_shared('model_dqn.pt')
            print(f"[Run] DQN avg reward: {avg:.3f}")
            self.env.close(); return

        if mode == 'ga':
            best_vec, best_f = self.ga.train_epoch(self.env, epoch=0, base_net=self.shared)
            self._sync_from_ga(best_vec)
            self.save_shared('model_ga.pt')
            print(f"[Run] GA best fitness: {best_f:.3f}")
            self.env.close(); return

        # hybrid loop
        epoch = 0
        while epoch < total_epochs:
            for block in schedule:
                if epoch >= total_epochs:
                    break
                algo = block['algo']
                epochs = int(block.get('epochs', 1))
                steps = int(block.get('steps_per_epoch', 2000))
                for _ in range(epochs):
                    if algo == 'dqn':
                        # ensure DQN uses latest shared
                        self.dqn.qnet.load_state_dict(self.shared.state_dict())
                        self.dqn.qtarget.load_state_dict(self.shared.state_dict())
                        avg = self.dqn.train_epoch(self.env, epoch=epoch, max_steps=steps)
                        # push back to shared
                        self.shared.load_state_dict(self.dqn.qnet.state_dict())
                        self.save_shared(f'model_epoch{epoch}_dqn.pt')
                        print(f"[Hybrid] Epoch {epoch} DQN avg reward: {avg:.3f}")
                    elif algo == 'ga':
                        best_vec, best_f = self.ga.train_epoch(self.env, epoch=epoch, base_net=self.shared)
                        self._sync_from_ga(best_vec)
                        self.save_shared(f'model_epoch{epoch}_ga.pt')
                        print(f"[Hybrid] Epoch {epoch} GA best fitness: {best_f:.3f}")
                    else:
                        raise ValueError(f"Unknown algo: {algo}")
                    epoch += 1
                    if epoch >= total_epochs:
                        break
        self.env.close()
        print("[Run] Done.")

# convenience loader
def load_cfg(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)