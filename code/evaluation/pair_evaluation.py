import argparse
import json

def human_to_gold(h):
    L,R = h.split("_vs_")
    return L,R

def pairwise_accuracy(json_path):
    count_agree = 0
    count_disagree = 0
    count_tie = 0
    p1_agree= 0.0
    p1_tie= 0.0
    p2_tie= 0.0
    p1_disagree= 0.0
    p2_disagree= 0.0
    with open(json_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            llm = item["llm"]
            logits = item["logits"]
            if llm == "agree":
                count_agree += 1
                p1_agree += logits["1"]
            elif llm == "tie":
                count_tie += 1
                p1_tie += logits["1"]
                p2_tie += logits["2"]
            elif llm == "disagree":
                count_disagree += 1
                p1_disagree += logits["1"]
                p2_disagree += logits["2"]

    total = count_agree + count_tie + count_disagree
    commit = count_agree + count_disagree

    pair_acc_all = count_agree / total
    tie_rate = count_tie / total
    disagree_rate = count_disagree / total
    commit_rate = commit/total
    acc_when_commit = count_agree/commit

    avg_p1_agree = p1_agree/count_agree
    avg_p2_disagree = p2_disagree/count_disagree
    metrics = {
       "Acc(All)": pair_acc_all,
       "Tie Rate":tie_rate,
       "Wrong Wins":disagree_rate,
       "Acc(No Ties)":acc_when_commit,

        "Avg Confidence (Corr)":avg_p1_agree,
        "Avg Confidence (Incorr)":avg_p2_disagree

    }
    return metrics

def overrate_mistake_rate(json_file):
    best_unacc_wins=best_unacc_lose=best_unacc_tie=0
    acc_unacc_wins=acc_unacc_lose=acc_unacc_tie=0
    best_acc_wins=best_acc_lose=best_acc_tie=0
    best_unacc_count =  acc_unacc_count = best_acc_count = 0
    with open(json_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            human = item["human"]
            llm = item["llm"]
            L,R = human_to_gold(human)
            if L=="best" and R == "unacceptable":
                if llm == "agree":
                    best_unacc_wins += 1
                elif llm == "disagree":
                    best_unacc_lose +=1
                elif llm == "tie":
                    best_unacc_tie +=1
                best_unacc_count+=1
            elif L=="acceptable" and R == "unacceptable":
                if llm == "agree":
                    acc_unacc_wins += 1
                elif llm == "disagree":
                    acc_unacc_lose +=1
                elif llm == "tie":
                    acc_unacc_tie +=1
                acc_unacc_count+=1

            elif L=="best" and R == "acceptable":
                if llm == "agree":
                    best_acc_wins += 1
                elif llm == "disagree":
                    best_acc_lose +=1
                elif llm == "tie":
                    best_acc_tie +=1
                best_acc_count+=1
        
    metrics={
        "Best vs. Unacc": {
            "Corr": best_unacc_wins / best_unacc_count,
            "Incorr": best_unacc_lose / best_unacc_count,
            "Tie": best_unacc_tie / best_unacc_count,
        },
        "Acc vs. Unacc": {
            "Corr": acc_unacc_wins / acc_unacc_count,
            "Incorr": acc_unacc_lose / acc_unacc_count,
            "Tie": acc_unacc_tie / acc_unacc_count,
        },
        "Best vs. Acc": {
            "Corr": best_acc_wins / best_acc_count,
            "Incorr": best_acc_lose / best_acc_count,
            "Tie": best_acc_tie / best_acc_count,
        },
    }
    return metrics

def print_plain(data, indent=0):
    pad = "  " * indent
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict):
                print(f"{pad}{key}:")
                print_plain(value, indent + 1)
            else:
                print(f"{pad}{key}: {value}")
    else:
        print(f"{pad}{data}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pairwise judgments")
    parser.add_argument("--path", required=True, help="Path to combined pairwise jsonl")
    args = parser.parse_args()

    metrics = pairwise_accuracy(args.path)
    metrics2 = overrate_mistake_rate(args.path)
    print("=== Pairwise Summary ===")
    print_plain(metrics)
    print("")
    print("=== Diff Graded Pairs Results ===")
    print_plain(metrics2)
