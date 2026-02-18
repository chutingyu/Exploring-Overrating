## When LLM Judges Inflate Scores: Exploring Overrating in Relevance Assessment

Code and prompts for the paper "When LLM Judges Inflate Scores: Exploring Overrating in Relevance Assessment".

### Structure
- `Explore_Overrating/code/overrating-behavior/`: pointwise and pairwise judging runners plus model wrappers.
- `Explore_Overrating/code/evaluation/`: evaluation and analysis scripts.
- `Explore_Overrating/prompts/`: prompt variants used in experiments.
Prompts in this folder are the exact text variants used for the runs reported in the paper.

### Pointwise judging
Run graded or binary judging on (qid, pid) pairs.

```bash
python Explore_Overrating/code/overrating-behavior/pointwise_main.py \
  --pred graded \
  --model Qwen/Qwen3-4B \
  --output outputs/qwen3_4B_graded.jsonl \
  --query_path path/to/queries.tsv \
  --passage_path path/to/collection.tsv \
  --qrels_path path/to/qrels.txt
```

### Pairwise judging
Run pairwise judging on (qid, pid1, pid2) pairs. Outputs two files: `_a.jsonl` and `_b.jsonl`.

```bash
python Explore_Overrating/code/overrating-behavior/pairwise_main.py \
  --model Qwen/Qwen3-4B \
  --output outputs/qwen4B.jsonl \
  --query_path path/to/queries.tsv \
  --passage_path path/to/collection.tsv \
  --pairs_path path/to/pair_qrels.txt
```

### Evaluation
Pointwise relevance evaluation:
```bash
python Explore_Overrating/code/evaluation/evaluate_relevant.py \
  --mode graded \
  --path outputs/qwen3_4B_graded.jsonl
```

Pairwise combine and evaluation:
```bash
python Explore_Overrating/code/evaluation/pair_combine.py \
  --path-a outputs/qwen4B_a.jsonl \
  --path-b outputs/qwen4B_b.jsonl \
  --out outputs/qwen4B.jsonl

python Explore_Overrating/code/evaluation/pair_evaluation.py \
  --path outputs/qwen4B.jsonl
```


