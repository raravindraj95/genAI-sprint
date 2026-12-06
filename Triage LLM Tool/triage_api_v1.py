import time
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

client = genai.Client()
MODEL = "gemini-3.5-flash-lite"
app = FastAPI(title="Ticket Triage API")


# What the caller sends us
class TriageRequest(BaseModel):
    email_text: str = Field(min_length=3, max_length=5000)


# What we promise to send back
class TicketInfo(BaseModel):
    summary: str = Field(min_length=5)
    priority: int = Field(ge=1, le=5)
    category: Literal["Billing", "Technical", "Account", "Other"]
    customer_name: str | None = None

def build_prompt(email_text):
    return f"""Read this customer email and return ONLY a JSON object with these keys:
- summary: short summary (string)
- priority: integer from 1 (low) to 5 (urgent)
- category: one of "Billing", "Technical", "Account", "Other"
- customer_name: the sender's name, or null if not given

Email:
{email_text}
"""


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
        except (ServerError, ClientError) as e:
            if isinstance(e, ClientError) and e.code != 429:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("LLM unavailable after retries")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage", response_model=TicketInfo)
def triage(req: TriageRequest):
    raw, finish = call_llm(build_prompt(req.email_text))
    try:
        return TicketInfo.model_validate_json(raw)
    except ValidationError:
        raise HTTPException(status_code=502, detail="LLM returned invalid output")