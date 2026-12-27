"""Apply the plan's learning-rate rule to finished G1 and G4 runs.

    env/bin/python scripts/gem_lr_rule.py g1_native16 g4_native16
    env/bin/python scripts/gem_lr_rule.py --choose 6e-5=g1_native16,g4_native16 \
        3e-4=g1_native16_lr3e4,g4_native16_lr3e4 1e-3=g1_native16_lr1e3,g4_native16_lr1e3

Validation Recall@1 is read from the checkpoint file names of each epoch.
"""
import glob
import sys
from typing import Dict, List


def epoch_recalls(run_name: str) -> List[float]:
    """Return pitts30k_val R@1 in percent for epochs 1 to 4 of the newest run."""
    folders = sorted(glob.glob(f"logs/checkpoints/{run_name}_[0-9]*"))
    if not folders:
        raise FileNotFoundError(f"No run folder for {run_name}")
    recalls: Dict[int, float] = {}
    for path in glob.glob(f"{folders[-1]}/*epoch*_R1=*.ckpt"):
        epoch = int(path.split("epoch")[1][:2])
        recalls[epoch] = 100 * float(path.split("R1=")[1][:-5])
    if sorted(recalls) != [0, 1, 2, 3]:
        raise ValueError(f"{run_name} has no checkpoint for every epoch")
    return [recalls[e] for e in range(4)]


def main() -> None:
    """Print the trigger decision, or the learning rate chosen across candidates."""
    if sys.argv[1:2] == ["--choose"]:
        scores = {}
        for item in sys.argv[2:]:
            lr, names = item.split("=", 1)
            finals = [epoch_recalls(n)[-1] for n in names.split(",")]
            scores[lr] = sum(finals) / len(finals)
            print(f"lr {lr}: final val R@1 " + ", ".join(f"{v:.2f}" for v in finals)
                  + f", mean {scores[lr]:.2f}")
        best = max(scores, key=lambda lr: (scores[lr], lr == "6e-5"))
        print(f"Use learning rate {best} for all eight runs.")
        return
    triggered = False
    for name in sys.argv[1:]:
        recalls = epoch_recalls(name)
        rise = recalls[3] - recalls[2]
        triggered |= rise >= 0.5
        print(f"{name}: " + ", ".join(f"{v:.2f}" for v in recalls)
              + f"; epoch 3 to 4 change {rise:+.2f}")
    if triggered:
        print("TRIGGERED: train G1 and G4 at 3e-4 and 1e-3, then run --choose.")
    else:
        print("Not triggered: keep 6e-5 for all eight runs.")


if __name__ == "__main__":
    main()
