from tqdm import tqdm
import os
import json
import os
import argparse
from pathlib import Path

from collections import defaultdict

def load_query(query_path):
    queries = {}
    with open(query_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in tqdm(lines):
        qid, query = line.strip().split("\t",1)
        queries[qid] = query
    return queries

def load_passage(passage_path):
    passages = {}
    with open(passage_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in tqdm(lines):
        pid, passage = line.strip().split("\t",1)
        passages[pid] = passage
    return passages

def load_pairs(pairs_path):
    pairs_dict = defaultdict(list)
    with open(pairs_path,'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
        qid, pid1, pid2, human = line.strip().split('\t')
        pairs_dict[qid].append((pid1, pid2, human))
    return pairs_dict

def load_result_output(output_path):
    results = []
    seen_pairs = set()

    if os.path.exists(output_path):
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f):
                item = json.loads(line)
                qid = item["qid"]
                pid1 = item["pid1"]
                pid2 = item["pid2"]
                key = (qid, pid1,pid2)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                results.append({
                    "qid":qid,
                    "pid1":pid1,
                    "pid2":pid2,
                    "human":item["human"],
                    "llm":item["llm"]
                })
    return results

def filter_exists(output, qid, pid1, pid2):
    for item in output:
        if item["qid"]==qid and item["pid1"]== pid1 and item["pid2"]==pid2:
            return True
    return False

def parse_args():
    parser = argparse.ArgumentParser(description="LLM Judge Evaluation")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name to use, e.g., Qwen/Qwen3-4B or google/gemma-3b-it")
    parser.add_argument("--output", type=str, required=True,
                        help="Output jsonl path to save the results")
    parser.add_argument("--query_path", type=str, required=True,
                        help="Path to the query .tsv file")
    parser.add_argument("--passage_path", type=str, required=True,
                        help="Path to the passage .tsv file")
    parser.add_argument("--pairs_path", type=str, required=True,
                        help="Path to the qrels file")
    parser.add_argument("--enable_thinking", action="store_true",
                        help="Enable Qwen thinking mode (only used when model is Qwen). Default is False.")
    return parser.parse_args()

def sanitize_filename(name: str) -> str:
    return name.split("/")[-1]

def get_missing_log_path(model_name, dataset_name,log_root="logs"):
    model_id = sanitize_filename(model_name)
    filename = f"{model_id}_pairwise_missing_pairs.txt"
    return os.path.join(log_root, dataset_name, filename)

def get_judge_by_model(model_name, enable_thinking=False):
    model_name_lower = model_name.lower()
    if "qwen" in model_name_lower:
        from llm_judge_qwen import LLMJudge_qwen as LLMJudge
    elif "gemma" in model_name_lower:
        from llm_judge_gemma import LLMJudge_gemma as LLMJudge
    elif "llama" in model_name_lower:
        from llm_judge_llama import LLMJudge_llama as LLMJudge
    elif "mistral" in model_name_lower:
        from llm_judge_mistral import LLMJudge_mistral as LLMJudge
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    if "qwen" in model_name_lower:
        return LLMJudge(model_name=model_name, enable_thinking=enable_thinking)
    return LLMJudge(model_name=model_name)

def pair_logits(logits_ab, logits_ba):
    pa1 = logits_ab["1"]
    pb1 = logits_ba["2"]
     
    pa2 = logits_ab["2"]
    pb2 = logits_ba["1"]

    A_score = (pa1+pb1)/2
    B_score = (pa2+pb2)/2

    return A_score, B_score

def main():
    args = parse_args()
    model_name = args.model
    output_path = args.output
    out_path = Path(output_path)
    if out_path.suffix == ".jsonl":
        jsonl_output_path = out_path
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        model_tag = sanitize_filename(model_name)
        jsonl_output_path = out_path / f"{model_tag}.jsonl"
    query_path = args.query_path
    passage_path = args.passage_path
    pairs_path = args.pairs_path


    queries = load_query(query_path)
    passages = load_passage(passage_path)
    pairs_dict = load_pairs(pairs_path)
    current_output = load_result_output(jsonl_output_path)
    llm_judge = get_judge_by_model(model_name, enable_thinking=args.enable_thinking)
    # llm_judge = LLMJudge(model_name="Qwen/Qwen3-4B")

    if "dl2019" in pairs_path:
        dataset_name = "dl2019"
    elif "dl2020" in pairs_path:
        dataset_name = "dl2020"
    else:
        dataset_name = "unknown"

    out_a = jsonl_output_path.with_name(f"{jsonl_output_path.stem}_a.jsonl")
    out_b = jsonl_output_path.with_name(f"{jsonl_output_path.stem}_b.jsonl")
    
    with open(out_a, 'w+',encoding = 'utf-8') as fa, \
        open(out_b,'w+',encoding = 'utf-8') as fb:
        for qid in tqdm(pairs_dict.keys()):
            query = queries[qid]
            for pid1, pid2, human in tqdm(pairs_dict[qid]):
                if filter_exists(current_output, qid, pid1,pid2):
                    continue
                passage1 = passages[pid1]
                passage2 = passages[pid2]
                result1, logits1 = llm_judge.judge(
                    query,
                    passage1,
                    pred="pairwise",
                    passage2=passage2,
                )

                if logits1 is None:
                    log_path = get_missing_log_path(model_name, dataset_name)
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)

                    with open(log_path, "a", encoding="utf-8") as logf:
                        logf.write(f"{qid}\t{pid1}\n{pid2}")
                        logf.flush()

                temp_json = {
                    "qid": qid,
                    "pid1": pid1,
                    "pid2":pid2,
                    "human": human,
                    "llm": result1,
                    "logits":logits1
                }
                fa.write(f'{json.dumps(temp_json)}\n')

                result2, logits2 = llm_judge.judge(
                    query,
                    passage2,
                    pred="pairwise",
                    passage2=passage1,
                )

                if logits2 is None:
                    log_path = get_missing_log_path(model_name, dataset_name)
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    
                    with open(log_path, "a", encoding="utf-8") as logf:
                        logf.write(f"{qid}\t{pid1}\n{pid2}")
                        logf.flush()

                temp_json = {
                    "qid": qid,
                    "pid1": pid1,
                    "pid2":pid2,
                    "human": human,
                    "llm": result2,
                    "logits":logits2
                }
                fb.write(f'{json.dumps(temp_json)}\n')

if __name__ == "__main__":
    main()
