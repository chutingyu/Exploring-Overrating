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

    def _apply_chat_template(self, messages):
        parts = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") for item in content if isinstance(item, dict)
                )
            parts.append(f"{role}: {content}")
        prompt = "\n".join(parts)
        return self.tokenizer(prompt, return_tensors="pt")


    def build_prompt(self, query, passage, pred, passage2=None):
        return super().build_prompt(query, passage, pred, passage2=passage2)
