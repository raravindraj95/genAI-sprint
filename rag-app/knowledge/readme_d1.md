Day 1: LLM basics and prompt engineering

What I built

FirstLLMCall.py: first Gemini API call, run at several temperatures
LLMCallDetails.py: prints the full response (finish reason, token usage)
prompt_lab.py: Prompt Lab, classifies support tickets with four prompting styles

Temperature and token experiments: findings

Temperature controls variety. Lower values give steadier answers, higher values give more varied wording for the same prompt.
Temperature 0.0 is not perfectly repeatable. Two runs of the same prompt at 0.0 returned different text, so outputs that must be exact need validation in code.
max_output_tokens is a hard cut-off. With a very small limit the API returned a half-finished answer instead of an error, and only finish_reason = MAX_TOKENS showed it was truncated.
Always check finish_reason and token usage. Truncated output can silently break downstream code such as JSON parsing, and usage_metadata shows the cost per call (prompt tokens + answer tokens).

Project 1: Prompt Lab

Classifies customer support tickets into Billing / Technical / Account / Other using four styles: zero-shot, few-shot, role-based and chain-of-thought. Every result is saved to results.csv.

Style	Accuracy	Total tokens
zero_shot	TODO	TODO
few_shot	TODO	TODO
role_based	TODO	TODO
chain_of_thought	TODO	TODO

TODO: copy the SUMMARY table from your run. Mention that the test set is small, so one wrong answer moves the percentages a lot.

Engineering note: the free tier returned 429 RESOURCE_EXHAUSTED when I sent requests too fast. I fixed it with retry plus backoff and a pause between calls.
