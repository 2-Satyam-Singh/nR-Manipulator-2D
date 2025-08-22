import math
import numpy as np
from dataclasses import dataclass

@dataclass
class RenderConfig:
    enabled: bool = False
    every_n_steps: int = 1
    block_on_show: bool = False

class ReacherNRKinematicEnv:
    """n‑link 2D planar arm with pure rotational joints.

    STATE (vector for NN):
      [ cos(theta_1), sin(theta_1), ..., cos(theta_n), sin(theta_n),
        (lengths_1..n?) optional,
        target_x, target_y,
        (dx,dy from fingertip to target?) optional ]

    ACTIONS: discrete indices into a codebook of Δθ direction vectors (length n),
             scaled by step_gain (radians per step).

    REWARD:  -w_dist * distance(fingertip, target)
             -w_action * ||Δθ||^2
             +success_bonus (once) if distance <= tol.

    NOTES: Using sin/cos(theta) avoids 2π periodicity discontinuities in observations
           (same trick used by Gym Reacher). The net learns a smooth mapping.
    """
    def __init__(self, cfg_env: dict, cfg_reward: dict, render_cfg: RenderConfig|None=None):
        # --- core configuration ---
        self.n = int(cfg_env.get('n_links', 2))
        self.step_gain = float(cfg_env.get('step_gain', 0.05))
        self.include_dxdy = bool(cfg_env.get('include_dxdy', True))
        self.include_lengths = bool(cfg_env.get('include_lengths', True))
        self.episode_len = int(cfg_env.get('episode_len', 150))
        self.tol_frac = float(cfg_env.get('target_tolerance', 0.02))
        self.joint_limit = float(cfg_env.get('joint_limit', math.pi))
        self.length_min = float(cfg_env.get('length_min', 0.05))
        self.length_max = float(cfg_env.get('length_max', 0.15))
        self.fixed_lengths = bool(cfg_env.get('fixed_lengths', False))
        self.codebook_mode = cfg_env.get('action_codebook', 'single_joint_pm1')

        # --- reward weights ---
        self.w_dist = float(cfg_reward.get('w_dist', 1.0))
        self.w_action = float(cfg_reward.get('w_action', 0.01))
        self.success_bonus = float(cfg_reward.get('success_bonus', 1.0))

        # --- state ---
        self.t = 0
        self.theta = np.zeros(self.n, dtype=np.float32)
        self.lengths = self._sample_lengths()
        self.target = np.zeros(2, dtype=np.float32)
        self._success_given = False

        # --- actions ---
        self.codebook = self._build_codebook()

        # --- renderer (lazy import matplotlib) ---
        self.render_cfg = render_cfg or RenderConfig(False, 1, False)
        self._renderer = None

    # ---------- geometry ----------
    def _sample_lengths(self):
        return np.random.uniform(self.length_min, self.length_max, size=self.n).astype(np.float32)
    def _total_length(self):
        return float(np.sum(self.lengths))
    def _sample_target(self):
        R = self._total_length() * 0.8
        r = np.random.uniform(0.1*R, R)
        a = np.random.uniform(-math.pi, math.pi)
        return np.array([r*math.cos(a), r*math.sin(a)], dtype=np.float32)
    def forward_kinematics(self, theta):
        cumsum = np.cumsum(theta)
        xs = np.cumsum(self.lengths * np.cos(cumsum))
        ys = np.cumsum(self.lengths * np.sin(cumsum))
        pts = np.stack([np.insert(xs,0,0.0), np.insert(ys,0,0.0)], axis=1)
        return pts.astype(np.float32)  # shape (n+1, 2)

    # ---------- codebook ----------
    def _build_codebook(self):
        if self.codebook_mode == 'single_joint_pm1':
            actions = [np.zeros(self.n, dtype=np.float32)]  # no-op
            for i in range(self.n):
                v = np.zeros(self.n, dtype=np.float32); v[i] = 1.0; actions.append(v)
                v = np.zeros(self.n, dtype=np.float32); v[i] = -1.0; actions.append(v)
            return np.stack(actions, axis=0)
        elif self.codebook_mode == 'all_joints_pm1':
            from itertools import product
            grid = list(product([-1.0, 0.0, 1.0], repeat=self.n))
            return np.array(grid, dtype=np.float32)
        else:
            # default to single_joint_pm1
            actions = [np.zeros(self.n, dtype=np.float32)]
            for i in range(self.n):
                v = np.zeros(self.n, dtype=np.float32); v[i] = 1.0; actions.append(v)
                v = np.zeros(self.n, dtype=np.float32); v[i] = -1.0; actions.append(v)
            return np.stack(actions, axis=0)
    def action_dim(self):
        return self.codebook.shape[0]

    # ---------- env API ----------
    def reset(self, *, lengths: np.ndarray|None=None):
        self.t = 0
        self._success_given = False
        if not self.fixed_lengths:
            self.lengths = self._sample_lengths() if lengths is None else lengths.astype(np.float32)
        self.theta = np.random.uniform(-0.1, 0.1, size=self.n).astype(np.float32)
        self.target = self._sample_target()
        return self._obs()

    def step(self, action_idx: int):
        action_idx = int(action_idx)
        delta = self.codebook[action_idx]
        self.theta = np.clip(self.theta + self.step_gain * delta, -self.joint_limit, self.joint_limit)
        self.t += 1

        ee = self.forward_kinematics(self.theta)[-1]
        dist = float(np.linalg.norm(ee - self.target))
        r = - self.w_dist * dist - self.w_action * float(np.dot(delta, delta))
        done = False
        tol = self.tol_frac * self._total_length()
        if (not self._success_given) and (dist <= tol):
            r += self.success_bonus
            self._success_given = True
            done = True
        if self.t >= self.episode_len:
            done = True

        return self._obs(), r, done, {"dist": dist}

    def _obs(self):
        sc = np.stack([np.cos(self.theta), np.sin(self.theta)], axis=1).reshape(-1).astype(np.float32)
        parts = [sc]
        if self.include_lengths:
            parts.append(self.lengths.astype(np.float32))
        parts.append(self.target.astype(np.float32))
        if self.include_dxdy:
            dxdy = (self.forward_kinematics(self.theta)[-1] - self.target).astype(np.float32)
            parts.append(dxdy)
        return np.concatenate(parts, axis=0)

    # ---------- rendering ----------
    def _ensure_renderer(self):
        if self._renderer is None:
            self._renderer = _MatplotlibRenderer(self)
    def render(self, force=False):
        if not self.render_cfg.enabled and not force:
            return
        if (self.t % max(1, self.render_cfg.every_n_steps) != 0) and not force:
            return
        self._ensure_renderer()
        self._renderer.draw()
    def close(self):
        if self._renderer is not None:
            self._renderer.close(block=self.render_cfg.block_on_show)

# Matplotlib-based drawer (kept separate from env logic)
class _MatplotlibRenderer:
    def __init__(self, env: ReacherNRKinematicEnv):
        import matplotlib.pyplot as plt
        self.env = env
        self.plt = plt
        self.plt.ion()
        self.fig, self.ax = plt.subplots()
        self.line, = self.ax.plot([], [], '-o', lw=3)
        L = env._total_length() + 0.25
        self.ax.set_xlim(-L, L)
        self.ax.set_ylim(-L, L)
        self.ax.set_aspect('equal', 'box')
        (self.target_plot,) = self.ax.plot([], [], 'rx', markersize=10)
        self.ax.set_title(f"n={env.n} links — training view")

    def draw(self):
        pts = self.env.forward_kinematics(self.env.theta)
        xs, ys = pts[:,0], pts[:,1]
        self.line.set_data(xs, ys)
        tx, ty = self.env.target
        self.target_plot.set_data([tx],[ty])
        L = self.env._total_length() + 0.25
        self.ax.set_xlim(-L, L)
        self.ax.set_ylim(-L, L)
        self.fig.canvas.draw(); self.fig.canvas.flush_events()

    def close(self, block=False):
        if block:
            self.plt.ioff(); self.plt.show()
        else:
            self.plt.close(self.fig)