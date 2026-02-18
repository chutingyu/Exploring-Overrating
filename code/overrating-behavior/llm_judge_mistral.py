from transformers import AutoModelForCausalLM, AutoTokenizer

from base_judge import BaseLLMJudge


class LLMJudge_mistral(BaseLLMJudge):
    def _init_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model_name, use_fast=False)

    def _init_model(self):
        return AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto",
        )

    def label_index(self):
        return -1

    def max_new_tokens(self):
        return 32


    def build_prompt(self, query, passage, pred, passage2=None):
        return super().build_prompt(query, passage, pred, passage2=passage2)
