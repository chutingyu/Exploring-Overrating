from transformers import AutoTokenizer, Gemma3ForCausalLM

from base_judge import BaseLLMJudge


class LLMJudge_gemma(BaseLLMJudge):
    def _init_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model_name)

    def _init_model(self):
        return Gemma3ForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype="auto"
        )

    def prepare_messages(self, prompt):
        return [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

    def build_prompt(self, query, passage, pred):
        return super().build_prompt(query, passage, pred)
