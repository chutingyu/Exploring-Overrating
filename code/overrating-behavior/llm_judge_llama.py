from transformers import AutoModelForCausalLM, AutoTokenizer

from base_judge import BaseLLMJudge


class LLMJudge_llama(BaseLLMJudge):
    def _init_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

    def _init_model(self):
        return AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto",
        )

    def find_label_pos(self, output_ids, label_token_ids):
        label_pos = None
        for i, tok_id in enumerate(output_ids):
            if tok_id in label_token_ids:
                label_pos = i
        return label_pos

 
    def build_prompt(self, query, passage, pred, passage2=None):
        return super().build_prompt(query, passage, pred, passage2=passage2)
