"""Check finished 600-step GeM runs against the plan's smoke criteria.

    env/bin/python scripts/gem_smoke_check.py g1_native16_smoke g2_native16_smoke ...
"""
import glob
import json
import sys
from typing import Dict, List

from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal.datastore import DataStore

WINDOW = 100


def read_history(run_name: str) -> List[Dict]:
    """Return the logged training rows of the newest run with this name."""
    folders = sorted(glob.glob(f"logs/wandb/run-*/files/config.yaml"))
    matches = []
    for path in folders:
        with open(path) as handle:
            if f"run_name: {run_name}\n" in handle.read():
                matches.append(path.split("/files/")[0])
    if not matches:
        raise FileNotFoundError(f"No W&B run named {run_name}")
    store = DataStore()
    store.open_for_scan(glob.glob(f"{matches[-1]}/run-*.wandb")[0])
    rows = []
    while True:
        data = store.scan_data()
        if data is None:
            break
        record = pb.Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") == "history":
            rows.append({
                (item.key or "/".join(item.nested_key)): json.loads(item.value_json)
                for item in record.history.item
            })
    return rows


def check(run_name: str) -> Dict:
    """Return the smoke criteria of one run and whether each passed."""
    rows = [r for r in read_history(run_name) if "train/ms_loss" in r]
    first, last = rows[:WINDOW], rows[-WINDOW:]
    mean = lambda part, key: sum(r[key] for r in part) / len(part)
    finite = all(r.get("train/nonfinite", 0) == 0 for r in rows)
    grads = all(
        r.get("train/linear_grad_norm", 0) > 0 and r.get("train/gem_p_grad", 0) != 0
        for r in last
    )
    return {
        "run": run_name,
        "steps": len(rows),
        "loss_first": mean(first, "train/ms_loss"),
        "loss_last": mean(last, "train/ms_loss"),
        "hard_last": mean(last, "train/hard_pairs"),
        "similarity_first": first[0].get("train/descriptor_similarity", float("nan")),
        "similarity_last": mean(last, "train/descriptor_similarity"),
        "checksums": [r.get("train/batch_checksum") for r in rows],
        "passed": (
            mean(last, "train/ms_loss") < mean(first, "train/ms_loss")
            and mean(last, "train/hard_pairs") < 240
            and mean(last, "train/descriptor_similarity")
            < first[0].get("train/descriptor_similarity", 1.0)
            and grads and finite
        ),
    }


def main() -> None:
    """Print one line per run and whether all variants saw the same images."""
    results = [check(name) for name in sys.argv[1:]]
    for r in results:
        verdict = "PASS" if r["passed"] else "FAIL"
        print(
            f"{verdict} {r['run']}: steps {r['steps']}, loss {r['loss_first']:.3f} -> "
            f"{r['loss_last']:.3f}, hard {r['hard_last']:.1f}, similarity "
            f"{r['similarity_first']:.3f} -> {r['similarity_last']:.3f}"
        )
    same = len({tuple(r["checksums"]) for r in results}) == 1
    print("Same training images for all runs:" , "yes" if same else "NO")


if __name__ == "__main__":
    main()
