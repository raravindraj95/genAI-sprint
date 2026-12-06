import logging
import time
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("triage")

client = genai.Client()
MODEL = "gemini-3.5-flash-lite"
app = FastAPI(title="Ticket Triage API")


class TriageRequest(BaseModel):
    email_text: str = Field(min_length=3, max_length=5000)


class TicketInfo(BaseModel):
    summary: str = Field(min_length=5)
    priority: int = Field(ge=1, le=5)
    category: Literal["Billing", "Technical", "Account", "Other"]
    customer_name: str | None = None


class LLMUnavailable(Exception):
    """Raised when the LLM stays busy or rate limited after retries."""


def call_llm(prompt):
    for attempt in range(5):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=300,
                    response_mime_type="application/json",
                ),
            )
            finish = str(r.candidates[0].finish_reason) if r.candidates else "NONE"
            return (r.text or "").strip(), finish
        except ServerError:
            wait = 10 * (attempt + 1)
        except ClientError as e:
            if e.code != 429:
                raise LLMUnavailable(f"client error {e.code}") from e
            wait = 10 * (attempt + 1)
        log.warning("LLM busy or rate limited, waiting %ss", wait)
        time.sleep(wait)
    raise LLMUnavailable("retries exhausted")


def build_prompt(email_text):
    return f"""Read this customer email and return ONLY a JSON object with these keys:
- summary: short summary (string)
- priority: integer from 1 (low) to 5 (urgent)
- category: one of "Billing", "Technical", "Account", "Other"
- customer_name: the sender's name, or null if not given

Email:
{email_text}
"""


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage", response_model=TicketInfo)
def triage(req: TriageRequest):
    base = build_prompt(req.email_text)
    prompt = base
    log.info("triage request, %d characters", len(req.email_text))  # never log the email itself

    for attempt in range(3):
        try:
            raw, finish = call_llm(prompt)
        except LLMUnavailable:
            raise HTTPException(
                status_code=503,
                detail="LLM service is busy or rate limited. Try again later.",
            )

        if "MAX_TOKENS" in finish:
            log.error("LLM output truncated; max_output_tokens too small")
            raise HTTPException(status_code=500, detail="LLM output was truncated.")

        try:
            return TicketInfo.model_validate_json(raw)
        except ValidationError as e:
            log.warning("attempt %d invalid output (%d errors)", attempt + 1, e.error_count())
            prompt = (
                f"{base}\nYour previous answer was:\n{raw}\n\n"
                f"It failed validation with:\n{e}\n\nReturn corrected JSON only."
            )

    raise HTTPException(status_code=502, detail="LLM returned invalid output after retries.")