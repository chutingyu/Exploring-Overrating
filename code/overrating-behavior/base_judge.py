import torch

from prompt_templates import build_prompt_with_labels


class BaseLLMJudge:
    def __init__(self, model_name, enable_thinking=False):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.tokenizer = self._init_tokenizer()
        self.model = self._init_model().eval()

    def _init_tokenizer(self):
        raise NotImplementedError

    def _init_model(self):
        raise NotImplementedError

    def label_index(self):
        return 0

    def max_new_tokens(self):
        return 256

    def prepare_messages(self, prompt):
        return [{"role": "user", "content": prompt}]

    def build_prompt(self, query, passage, pred, passage2=None):
        return build_prompt_with_labels(
            self.tokenizer,
            query,
            passage,
            pred,
            index=self.label_index(),
            passage2=passage2,
        )

    def find_label_pos(self, output_ids, label_token_ids):
        for i, tok_id in enumerate(output_ids):
            if tok_id in label_token_ids:
                return i
        return None

    def _apply_chat_template(self, messages):
        kwargs = dict(
            messages=messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        if self.enable_thinking:
            try:
                kwargs["enable_thinking"] = True
                return self.tokenizer.apply_chat_template(**kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
        return self.tokenizer.apply_chat_template(**kwargs)

    def label_keys_for_pred(self, pred, label_token_ids):
        if pred == "binary":
            return ["0", "1"]
        if pred == "graded":
            return ["0", "1", "2", "3"]
        if pred == "pairwise":
            return ["1", "2"]
        return [str(i) for i in range(len(label_token_ids))]

    def judge(self, query, passage, pred=None, passage2=None):
        prompt, label_token_ids = self.build_prompt(query, passage, pred, passage2=passage2)
        messages = self.prepare_messages(prompt)
        model_inputs = self._apply_chat_template(messages).to(self.model.device)
        input_len = model_inputs["input_ids"].shape[-1]

        generation = self.model.generate(
            **model_inputs,
            max_new_tokens=self.max_new_tokens(),
            do_sample=False,
            temperature=0.0,
            top_p=1,
            return_dict_in_generate=True,
            output_scores=True,
        )

        output_ids = generation.sequences[0][input_len:-1].tolist()
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip("\n")

        label_pos = self.find_label_pos(output_ids, label_token_ids)
        if label_pos is None:
            return content, None

        logits_for_label = generation.scores[label_pos][0]
        norm_score = torch.nn.functional.softmax(logits_for_label, dim=0)

        keys = self.label_keys_for_pred(pred, label_token_ids)
        logits_dict = {
            keys[i]: float(norm_score[token_id].detach().cpu())
            for i, token_id in enumerate(label_token_ids)
        }
        return content, logits_dict
