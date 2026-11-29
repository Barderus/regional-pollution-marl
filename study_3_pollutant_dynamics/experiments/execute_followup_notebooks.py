"""Execute the Study 3 post-hoc and heterogeneous-objective notebooks."""
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks" / "marl_experiments"

for name in ("08_long_horizon_sustainability.ipynb",
             "09_reward_structures_regional_behavior.ipynb",
             "10_ippo_longer_episode_training.ipynb",
             "11_heterogeneous_objectives.ipynb"):
    path = NOTEBOOKS / name
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT.parent)}},
    ).execute()
    nbformat.write(notebook, path)
    print(f"Executed {name}", flush=True)
