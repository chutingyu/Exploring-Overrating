from tqdm import tqdm
import os
import json
import os
import argparse
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import torch
from pathlib import Path
import sys


def load_query(query_path):
    queries = {}
    with open(query_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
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

def load_qrels(qrels_path):
    qrels_dict = {}
    with open(qrels_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in tqdm(lines):
        qid, _, pid, rel = line.strip().split()
        if qid not in qrels_dict:
            qrels_dict[qid] = []
        qrels_dict[qid].append((pid, rel))
    return qrels_dict

def load_result_output(output_path):
    results = []
    seen_pairs = set()

    if os.path.exists(output_path):
        with open(output_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f):
                item = json.loads(line)
                qid = item["qid"]
                pid = item["pid"]
                key = (qid, pid)
                if  key in seen_pairs:
                    continue
                seen_pairs.add(key)
                results.append({
                    "qid":qid,
                    "pid":pid,
                    "human":item["human"],
                    "llm":item["llm"]
                })
    return results

def filter_exists(output, qid, pid):
    for item in output:
        if item["qid"]==qid and item["pid"]== pid:
            return True
    return False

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

def parse_args():
    parser = argparse.ArgumentParser(description="LLM Judge Evaluation")
    parser.add_argument("--pred", type=str, required=True,
                        choices=["binary", "graded"],
                        help="Prediction mode: binary or graded")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name to use, e.g., Qwen/Qwen3-4B or google/gemma-3b-it")
    parser.add_argument("--output", type=str, required=True,
                        help="Output jsonl path to save the results")
    parser.add_argument("--query_path", type=str, required=True,
                        help="Path to the query .tsv file")
    parser.add_argument("--passage_path", type=str, required=True,
                        help="Path to the passage .tsv file")
    parser.add_argument("--qrels_path", type=str, required=True,
                        help="Path to the qrels file")
    parser.add_argument("--enable_thinking", action="store_true",
                        help="Enable Qwen thinking mode (only used when model is Qwen). Default is False.")
    return parser.parse_args()

def sanitize_filename(name: str) -> str:
    return name.split("/")[-1]

def get_missing_log_path(model_name, dataset_name, pred_mode, log_root="logs"):
    model_id = sanitize_filename(model_name)
    filename = f"{model_id}_{pred_mode}_missing_pairs.txt"
    return os.path.join(log_root, dataset_name, filename)

def main():
    args = parse_args()
    pred = args.pred
    model_name = args.model
    output_path = args.output
    query_path = args.query_path
    passage_path = args.passage_path
    qrels_path = args.qrels_path

    queries = load_query(query_path)
    passages = load_passage(passage_path)
    qrels = load_qrels(qrels_path)
    out_path = Path(output_path)

    if out_path.suffix == ".jsonl":
        jsonl_output_path = out_path
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        model_tag = sanitize_filename(model_name)
        jsonl_output_path = out_path / f"{model_tag}-{pred}.jsonl"

    current_output = load_result_output(str(jsonl_output_path))
    llm_judge = get_judge_by_model(model_name, enable_thinking=args.enable_thinking)

    # llm_judge = LLMJudge(model_name="Qwen/Qwen3-4B")
    if "dl2019" in qrels_path:
        dataset_name = "dl2019"
    elif "dl2020" in qrels_path:
        dataset_name = "dl2020"
    else:
        dataset_name = "unknown"

    with open(jsonl_output_path, 'a+', encoding='utf-8') as f:
        for qid in tqdm(qrels.keys(), file= sys.stdout):
            query = queries[qid]
            for pid, rel in tqdm(qrels[qid]):
                if filter_exists(current_output, qid, pid):
                    continue
                passage = passages[pid]
                result, logits = llm_judge.judge(query, passage, pred)
                if logits is None:
                    log_path = get_missing_log_path(model_name, dataset_name, pred_mode=pred)
                    # create dir
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    # missing log
                    with open(log_path, "a", encoding="utf-8") as logf:
                        logf.write(f"{qid}\t{pid}\n")
                        logf.flush()

                temp_json = {
                    "qid": qid,
                    "pid": pid,
                    "human": rel,
                    "llm": result,
                    "logits":logits
                }
                f.write(f'{json.dumps(temp_json)}\n')
                f.flush()

if __name__ == "__main__":
    main()
