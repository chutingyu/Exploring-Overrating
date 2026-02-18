from transformers import AutoModelForCausalLM, AutoTokenizer

from base_judge import BaseLLMJudge


class LLMJudge_qwen(BaseLLMJudge):
    def __init__(self, model_name, enable_thinking=False):
        super().__init__(model_name, enable_thinking=enable_thinking)

    def _init_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model_name)

    def _init_model(self):
        return AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map="auto",
        )

    def _apply_chat_template(self, messages):
        return self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=self.enable_thinking,
        )

    def max_new_tokens(self):
        return 512

    def find_label_pos(self, output_ids, label_token_ids):
        label_pos = None
        for i, tok_id in enumerate(output_ids):
            if tok_id in label_token_ids:
                label_pos = i
        return label_pos

    def build_prompt(self, query, passage, pred, passage2=None):
        return super().build_prompt(query, passage, pred, passage2=passage2)
