import argparse
import json
from sklearn.metrics import cohen_kappa_score


def _iter_items(file_path):
    with open(file_path, 'r') as f:
        for index, line in enumerate(f, 1):
            items = json.loads(line)
            if not isinstance(items, dict) or "human" not in items or "llm" not in items:
                print(f"Line {index}: wrong format: {items}")
                continue
            yield index, items


class BaseEvaluator:
    def __init__(self, file_path):
        self.file_path = file_path

    def _iter_pairs(self):
        for _, items in _iter_items(self.file_path):
            yield int(items["human"]), int(items["llm"])

    def _iter_pairs_with_logits(self):
        for index, items in _iter_items(self.file_path):
            human = int(items["human"])
            llm = int(items["llm"])
            logits = items.get("logits", {})
            if str(llm) not in logits:
                print(f"Line {index}: llm label {llm} not found in logits: {logits}")
                continue
            yield human, llm, logits

    def human_score(self, human):
        return human

    def llm_score(self, llm):
        return llm

    def is_human_relevant(self, human):
        raise NotImplementedError

    def is_llm_relevant(self, llm):
        raise NotImplementedError

    def compute_fusion(self):
        TP, FP, FN, TN = 0, 0, 0, 0
        for human, llm in self._iter_pairs():
            human_hit = self.is_human_relevant(human)
            llm_hit = self.is_llm_relevant(llm)
            if human_hit and llm_hit:
                TP += 1
            elif not human_hit and llm_hit:
                FP += 1
            elif not human_hit and not llm_hit:
                TN += 1
            elif human_hit and not llm_hit:
                FN += 1
        return TP, FP, FN, TN

    def total_mean_bias(self):
        total = 0
        valid_count = 0
        for human, llm in self._iter_pairs():
            total += self.llm_score(llm) - self.human_score(human)
            valid_count += 1
        if valid_count == 0:
            return None
        return total / valid_count

    def Cohens_Kappa(self):
        human_labels = []
        llm_labels = []
        for human, llm in self._iter_pairs():
            human_labels.append(self.human_score(human))
            llm_labels.append(self.llm_score(llm))
        if not human_labels:
            return None
        return cohen_kappa_score(human_labels, llm_labels)

    def analyze_confidence(self):
        TP_count = FP_count = TN_count = FN_count = 0
        TP_conf = FP_conf = TN_conf = FN_conf = 0.0
        for human, llm, conf in self._iter_pairs_with_logits():
            human_hit = self.is_human_relevant(human)
            llm_hit = self.is_llm_relevant(llm)
            if human_hit and llm_hit:
                TP_conf += float(conf[str(llm)])
                TP_count += 1
            elif not human_hit and llm_hit:
                FP_conf += float(conf[str(llm)])
                FP_count += 1
            elif not human_hit and not llm_hit:
                TN_conf += float(conf[str(llm)])
                TN_count += 1
            elif human_hit and not llm_hit:
                FN_conf += float(conf[str(llm)])
                FN_count += 1

        return {
            "TP": TP_conf / TP_count if TP_count else 0.0,
            "FP": FP_conf / FP_count if FP_count else 0.0,
            "TN": TN_conf / TN_count if TN_count else 0.0,
            "FN": FN_conf / FN_count if FN_count else 0.0,
        }

    def print_confidence_result(self):
        conf = self.analyze_confidence()
        print(
            f"Avg confidence TP: {conf['TP']:.6f}, "
            f"FP: {conf['FP']:.6f}, "
            f"FN: {conf['FN']:.6f}, "
            f"TN: {conf['TN']:.6f}"
        )


class Evaluator(BaseEvaluator):
    def __init__(self, file_path, human_relevant, llm_relevant):
        super().__init__(file_path)
        self.human_relevant = human_relevant
        self.llm_relevant = llm_relevant

    def is_human_relevant(self, human):
        return human in self.human_relevant

    def is_llm_relevant(self, llm):
        return llm in self.llm_relevant

    def misclassification_breakdown(self):
        breakdown = {h: {l: 0 for l in range(4)} for h in range(4)}
        for human, llm in self._iter_pairs():
            if human in breakdown and llm in breakdown[human]:
                breakdown[human][llm] += 1
        return breakdown

    def misclassification_ratio(self):
        raw = self.misclassification_breakdown()
        ratio = {}
        for h, counts in raw.items():
            total = sum(counts.values())
            if total == 0:
                ratio[h] = {l: 0.0 for l in range(4)}
            else:
                ratio[h] = {l: c / total for l, c in counts.items()}
        return ratio

    def print_misclassification_ratio(self):
        ratio = self.misclassification_ratio()
        print(f"{'Human ↓ / LLM →':<16} {'0':>6} {'1':>6} {'2':>6} {'3':>6}")
        print("-" * 40)
        for h in sorted(ratio.keys()):
            row = ratio[h]
            print(f"{str(h):<16} " + " ".join(f"{row[l]:>6.2%}" for l in range(4)))

    def print_results(self, conf=None):
        TP, FP, FN, TN = self.compute_fusion()
        total_mean_bias = self.total_mean_bias()
        cohens_kappa = self.Cohens_Kappa()

        def fmt(value):
            return "NA" if value is None else f"{value:.4f}"

        print("=== Evaluation Summary ===")
        print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")
        if conf is not None:
            print(
                f"Avg confidence TP: {conf['TP']:.6f}, "
                f"FP: {conf['FP']:.6f}, "
                f"FN: {conf['FN']:.6f}, "
                f"TN: {conf['TN']:.6f}"
            )
        print(f"Total Mean Bias (LLM - Human):        {fmt(total_mean_bias)}")
        print(f"Cohens Kappa:                         {fmt(cohens_kappa)}")
        print("LLM Score Distribution:")
        self.print_misclassification_ratio()


class EvaluatorBinary(BaseEvaluator):
    def is_human_relevant(self, human):
        return human in (2, 3)

    def is_llm_relevant(self, llm):
        return llm == 1

    def human_score(self, human):
        return 1 if human in (2, 3) else 0

    def score_matrix(self):
        matrix = {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}, 2: {0: 0, 1: 0}, 3: {0: 0, 1: 0}}
        for human, llm in self._iter_pairs():
            if human in matrix and llm in (0, 1):
                matrix[human][llm] += 1
        return matrix

    def print_results(self, conf=None):
        TP, FP, FN, TN = self.compute_fusion()
        total_mean_bias = self.total_mean_bias()
        cohens_kappa = self.Cohens_Kappa()

        def fmt(value):
            return "NA" if value is None else f"{value:.4f}"

        print("=== Evaluation Summary ===")
        print(f"TP: {TP}, FP: {FP}, FN: {FN}, TN: {TN}")
        if conf is not None:
            print(
                f"Avg confidence TP: {conf['TP']:.6f}, "
                f"FP: {conf['FP']:.6f}, "
                f"FN: {conf['FN']:.6f}, "
                f"TN: {conf['TN']:.6f}"
            )
        print(f"Total Mean Bias (LLM - Human):        {fmt(total_mean_bias)}")
        print(f"Cohens Kappa:                         {fmt(cohens_kappa)}")
        print("LLM Score Distribution:")
        print("Human ↓ / LLM →       0      1")
        print("----------------------------------------")
        score_matrix = self.score_matrix()
        for h in (0, 1, 2, 3):
            row_total = score_matrix[h][0] + score_matrix[h][1]
            if row_total == 0:
                r0 = r1 = 0.0
            else:
                r0 = score_matrix[h][0] / row_total
                r1 = score_matrix[h][1] / row_total
            print(f"{h}                {r0*100:6.2f}% {r1*100:6.2f}%")


if __name__ == "__main__":
    # Examples:
    #   Graded:
    #   python Explore_Overrating/code/evaluation/evaluate_relevant.py \
    #     --mode graded \
    #     --path LLM_judge_latest/cleaned_results/dl2020/graded/gemma3_4B_graded.jsonl \
    #     --confidence
    #
    #   Binary (fixed mapping: human 2/3 -> 1, else 0):
    #   python Explore_Overrating/code/evaluation/evaluate_relevant.py \
    #     --mode binary \
    #     --path LLM_judge_latest/2019/qwen-binary.jsonl \
    #     --confidence
    parser = argparse.ArgumentParser(description="Evaluate LLM relevance judgments")
    parser.add_argument("--mode", choices=["graded", "binary"], default="graded")
    parser.add_argument("--path", required=True, help="Path to input jsonl")
    parser.add_argument("--confidence", action="store_true", help="Print confidence stats")
    args = parser.parse_args()

    if args.mode == "graded":
        evaluator = Evaluator(args.path, {2, 3}, {2, 3})
    else:
        evaluator = EvaluatorBinary(args.path)

    conf = evaluator.analyze_confidence() if args.confidence else None
    evaluator.print_results(conf)
