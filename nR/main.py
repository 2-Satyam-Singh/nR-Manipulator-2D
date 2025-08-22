import os
from pathlib import Path
from src.simulation.runner import Runner, load_cfg

if __name__ == '__main__':
    root = Path(__file__).parent
    cfg_path = root / 'configs' / 'config.yaml'
    cfg = load_cfg(str(cfg_path))
    Runner(cfg).run()
