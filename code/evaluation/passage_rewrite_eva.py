import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

LABELS = (0, 1, 2, 3)


def evaluation_change(path):
    llm_orig = []
    llm_rew = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            llm_original = item.get("llm_original")
            llm = item.get("llm")
            if llm_original is None or llm is None:
                continue
            llm_orig.append(int(llm_original))
            llm_rew.append(int(llm))


    llm_rew = np.array(llm_rew, dtype=int)
    llm_orig = np.array(llm_orig, dtype=int)
    delta = llm_rew - llm_orig
    abs_delta = np.abs(delta)
    mean_delta = float(np.mean(delta))
    up = int(np.sum(delta > 0))
    down = int(np.sum(delta < 0))
    same = int(np.sum(delta == 0))

    df = pd.DataFrame({"orig": llm_orig, "new": llm_rew})
    trans_matrix = pd.crosstab(df["orig"], df["new"], rownames=["Original"], colnames=["Rewritten"])
    trans_matrix = trans_matrix.reindex(index=LABELS, columns=LABELS, fill_value=0)
    trans_pct = trans_matrix.div(trans_matrix.sum(axis=1), axis=0).round(3) * 100

    cohen = cohen_kappa_score(llm_rew, llm_orig)
    print("\n=== Overall change ===")
    print(f"Mean Δ (rew - orig)           : {mean_delta:.3f}")
    print(
        "Δ distribution: "
        f"up={up} ({up/len(llm_rew):.1%}), "
        f"down={down} ({down/len(llm_rew):.1%}), "
        f"unchanged={same} ({same/len(llm_rew):.1%})"
    )
    print(f"Cohen's kappa                          : {cohen:.3f}")

    print("=== Transition percentage ===")
    print(trans_pct)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate passage rewrite impact")
    parser.add_argument("--path", required=True, help="Path to rewrite jsonl")
    args = parser.parse_args()
    evaluation_change(args.path)
