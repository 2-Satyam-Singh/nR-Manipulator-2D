import os, csv
from typing import Sequence

class CSVLogger:
    """
    Append-only CSV logger for all agent attempts (RL or GA).
    Columns:
    epoch, t, algo, state[], action_idx, action_vec[], reward, next_state[], done
    """
    def __init__(self, filepath: str):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        if not os.path.exists(filepath):
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'epoch','t','algo','state','action_idx','action_vec','reward','next_state','done'])
    def log(self, epoch: int, t: int, algo: str,
            state: Sequence[float], action_idx: int|None, action_vec: Sequence[float]|None,
            reward: float, next_state: Sequence[float], done: bool):
        with open(self.filepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                int(epoch), int(t), str(algo), list(map(float, state)),
                None if action_idx is None else int(action_idx),
                None if action_vec is None else list(map(float, action_vec)),
                float(reward), list(map(float, next_state)), bool(done)
            ])