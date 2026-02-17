def build_prompt(query, passage, pred, passage2=None):
    if pred == "binary":
        return f"""Given a query and a passage, you must provide a binary relevance judgment on an integer scale of 0 or 1 with the following meanings:
                            0 = represents that passage is not relevant to the query
                            1 = represents that passage is relevant to the query

                            Important Instruction: Assign 1 only if the passage meaningfully addresses to or directly answers the query intent; otherwise assign 0.

                            Query: {query}
                            Passage: {passage}

                            Split this problem into steps:
                            Consider the underlying intent of the search.
                            Measure how well the content matches a likely intent of the query (M).
                            Measure how trustworthy the passage is (T).
                            Consider the aspects above and the relative importance of each, and decide on a final binary label (O).
                            Final label must be either 0 or 1.
                            Do not provide any code in result. Provide each score in the format of: ##final label: score without providing any reasoning."""

    elif pred == "graded":
        return f"""Given a query and a passage, you must provide a score on an integer scale of 0 to 3 with the following meanings:
                            0 = represent that the passage has nothing to do with the query, 
                            1 = represents that the passage seems related to the query but does not answer it, 
                            2 = represents that the passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information and 
                            3 = represents that the passage is dedicated to the query and contains the exact answer.

                            Important Instruction: Assign category 1 if the passage is somewhat related to the topic but not completely, category 2 if passage presents something very important related to the entire topic but also has some extra information and category 3 if the passage only and entirely refers to the topic. If none of the above satisfies give it category 0.

                            Query: {query}
                            Passage: {passage}

                            Split this problem into steps:
                            Consider the underlying intent of the search.
                            Measure how well the content matches a likely intent of the query (M).
                            Measure how trustworthy the passage is (T).
                            Consider the aspects above and the relative importance of each, and decide on a final score (O). Final score must be an integer value only.
                            Do not provide any code in result. Provide each score in the format of: ##final score: score without providing any reasoning."""
    elif pred == "pairwise":
        if passage2 is None:
            raise ValueError("Pairwise mode requires two passages.")
        return f"""Given a query and two passages, you must decide which passage is more relevant to the query with the following meanings:
                        1= passage 1 is more relevant than passage 2
                        2= passage 2 is more relevant than passage 1
                        Important Instruction: Assign 1 only if the passage1 is more relevant to the query intent; otherwise assign 2.
                        Query: {query}
                        Passage 1: {passage}
                        Passage 2: {passage2}

                        Split this problem into steps:
                        Consider the underlying intent of the search.
                        Measure how well each passage matches a likely intent of the query (M).
                        Measure how trustworthy each passage is (T).
                        Consider the aspects above and the relative importance of each, and decide on a final binary label (O).
                        Final label must be either 1 or 2.
                        Do not provide any code in result. Provide each label in the format of:##final label: score without providing any reasoning."""

def label_token_ids(tokenizer, labels, index=0):
    return [tokenizer.encode(label, add_special_tokens=False)[index] for label in labels]


def build_prompt_with_labels(tokenizer, query, passage, pred, index=0, passage2=None):
    prompt = build_prompt(query, passage, pred, passage2=passage2)
    if pred == "binary":
        label_ids = label_token_ids(tokenizer, ["0", "1"], index=index)
    elif pred == "graded":
        label_ids = label_token_ids(tokenizer, ["0", "1", "2", "3"], index=index)
    elif pred == "pairwise":
        label_ids = label_token_ids(tokenizer, ["1", "2"], index=index)
    else:
        raise ValueError(f"Unsupported pred: {pred}")
    return prompt, label_ids
