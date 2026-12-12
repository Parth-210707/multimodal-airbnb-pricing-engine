import subprocess
import sys

STEPS = [
    [sys.executable, "-m", "src.data.prepare_data"],
    [sys.executable, "-m", "src.models.baselines"],
    [sys.executable, "-m", "src.models.multimodal_net"],
    [sys.executable, "-m", "src.uncertainty.conformal"],
    [sys.executable, "-m", "src.models.train_live_serving"],
]

if __name__ == "__main__":
    for cmd in STEPS:
        print(f"\n>>> Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    print("\nAll V2 pipeline steps completed successfully.")
