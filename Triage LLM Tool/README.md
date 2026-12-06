# Ticket Triage API (Version 2)

FastAPI service that reads a customer email and returns validated JSON:
summary, priority (1-5), category, customer name.

## How it works
1. Request body is validated by Pydantic (`TriageRequest`).
2. Gemini is asked for JSON only (`response_mime_type=application/json`).
3. Output is validated against `TicketInfo`. If invalid, the validation error
   is sent back to the model and it retries (max 3 attempts).
4. A truncated output (`MAX_TOKENS`) is detected and reported, not retried.

## Endpoints
- `GET /health`
- `POST /triage` body: `{"email_text": "..."}`

## Error handling
| Status | Meaning |
|---|---|
| 422 | Bad request from the caller |
| 502 | LLM returned invalid output after retries |
| 503 | LLM busy or rate limited |
| 500 | Truncated output (server config) |

## Run
    pip install "fastapi[standard]" pydantic google-genai pytest httpx
    set GEMINI_API_KEY=your_key   (Windows)
    fastapi dev triage_api.py

## Tests
    pytest -v        ([N] tests, LLM mocked: fast, free, repeatable)

## What I learned
- [Your finding: e.g. at 30 max tokens 0/5 outputs were valid; at 300, 5/5]
- Valid JSON is not the same as correct content.
- Retry with error feedback fixes model mistakes, not config mistakes.

## Next improvements
- Async client, API key auth, rate limiting, evaluation set for accuracy