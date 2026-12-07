Day 2: FastAPI, Pydantic and structured LLM output

What I built

Validate_llm_json.py: extracts structured JSON from customer emails, validates it with Pydantic, and on failure sends the validation error back to the model for a retry
triage_api_v2.py: Ticket Triage API (FastAPI)
test_triage_api.py: 8 tests with the LLM mocked

Ticket Triage API

POST /triage takes {"email_text": "..."} and returns validated JSON: summary, priority (1-5), category, customer_name. GET /health returns {"status": "ok"}.

How it works:

The request body is validated by Pydantic (TriageRequest).
Gemini is asked for JSON only (response_mime_type="application/json").
The output is validated against TicketInfo. If invalid, the validation error is sent back to the model (max 3 attempts).
A truncated output (MAX_TOKENS) is detected and reported, not retried.
Status	Meaning
422	Invalid request from the caller (set by FastAPI and Pydantic)
502	LLM returned invalid output after retries
503	LLM busy or rate limited after retries
500	Output truncated (a configuration problem on my side)

Run

fastapi dev triage_api_v2.py
pytest -v

Results

Setting	Result
max_output_tokens=300, 5 test emails	5/5 valid on the first try
max_output_tokens=30, 5 test emails	0/5 valid, 15 wasted calls (3 attempts each)
pytest, LLM mocked	8 passed in about 3 seconds

Findings

Retry with error feedback fixes mistakes the model makes. It cannot fix a configuration problem: with a 30-token limit every retry was cut off again. Checking finish_reason before validating avoids wasted retries.
JSON mode did not visibly change validity in my test. It only guarantees JSON syntax, and Pydantic still enforces my fields and ranges.
Even at temperature 0, the wording of the summary varied between runs while category and priority stayed the same.
Valid output is not the same as correct output. asdf ??? produced a perfectly valid object.
Mocking call_llm makes tests fast, free and repeatable, but it leaves the retry logic inside call_llm itself untested.
