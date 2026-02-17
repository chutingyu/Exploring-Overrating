import argparse
import json


def average_swap_logits(logits_a, logits_b):
    a1 = logits_a["1"]
    a2 = logits_a["2"]
    b1 = logits_b["1"]
    b2 = logits_b["2"]
    return (a1 + b2) / 2, (a2 + b1) / 2


def infer_pair_decision(llm_a, llm_b):
    if llm_a == "1" and llm_b == "2":
        return "agree"
    if llm_a == "2" and llm_b == "1":
        return "disagree"
    if llm_a == llm_b:
        return "tie"
    return "tie"


def merge_pair_row(line_a, line_b):
    logits_a, logits_b = average_swap_logits(line_a["logits"], line_b["logits"])
    return {
        "qid": line_a["qid"],
        "pid1": line_a["pid1"],
        "pid2": line_a["pid2"],
        "human": line_a["human"],
        "llm": infer_pair_decision(line_a["llm"], line_b["llm"]),
        "logits": {"1": logits_a, "2": logits_b},
    }


def combine_pairwise_swaps(path_a, path_b, out_path):
    with (
        open(path_a, "r", encoding="utf-8") as fa,
        open(path_b, "r", encoding="utf-8") as fb,
        open(out_path, "w", encoding="utf-8") as fo,
    ):
        for idx, (line_a, line_b) in enumerate(zip(fa, fb), 1):
            ra = json.loads(line_a)
            rb = json.loads(line_b)
            key_a = (ra.get("qid"), ra.get("pid1"), ra.get("pid2"))
            key_b = (rb.get("qid"), rb.get("pid1"), rb.get("pid2"))
            if key_a != key_b:
                raise ValueError(f"Line {idx}: key mismatch {key_a} != {key_b}")
            fo.write(json.dumps(merge_pair_row(ra, rb)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine pairwise swap outputs")
    parser.add_argument("--path-a", required=True)
    parser.add_argument("--path-b", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    combine_pairwise_swaps(args.path_a, args.path_b, args.out)
