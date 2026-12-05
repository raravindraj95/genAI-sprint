# Prompt Lab classifies support tickets using four prompting styles, zero-shot,
# few-shot, role-based and chain-of-thought.
# It saves results to CSV and compares accuracy and token use.

import csv
import time
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

client = genai.Client()
MODEL = "gemini-3.5-flash-lite"
LABELS = ["Billing", "Technical", "Account", "Other"]

# (ticket text, correct label)
TICKETS = [
    ("I was charged twice for my subscription this month.", "Billing"),
    ("The app crashes every time I open the settings page.", "Technical"),
    ("I forgot my password and the reset email never arrives.", "Account"),
    ("How do I get a refund for the annual plan?", "Billing"),
    ("The dashboard is very slow and sometimes shows an error 500.", "Technical"),
    ("Please change the email address on my account.", "Account"),
    ("Do you have an office in Chennai?", "Other"),
    ("My invoice shows the wrong company name.", "Billing"),
]

STYLES = ["zero_shot", "few_shot", "role_based", "chain_of_thought"]


def build_prompt(style, ticket):
    task = (
        f"Classify this support ticket into one of: {', '.join(LABELS)}.\n"
        f"Ticket: {ticket}\n"
    )
    if style == "zero_shot":
        return task + "Answer with only the label."
    if style == "few_shot":
        examples = (
            "Examples:\n"
            "Ticket: I can't log in to my account. -> Account\n"
            "Ticket: The page won't load on my phone. -> Technical\n"
            "Ticket: Why was I billed 500 rupees? -> Billing\n\n"
        )
        return examples + task + "Answer with only the label."
    if style == "role_based":
        return (
            "You are a senior customer support triage specialist. "
            + task
            + "Answer with only the label."
        )
    if style == "chain_of_thought":
        return task + (
            "Think step by step in 2-3 short sentences, then end with a "
            "final line exactly like: Label: <one label>"
        )


def ask(prompt, tries=4):
    for attempt in range(tries):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0, max_output_tokens=300
                ),
            )
            u = r.usage_metadata
            finish = str(r.candidates[0].finish_reason) if r.candidates else "NONE"
            return (
                (r.text or "").strip(),
                u.prompt_token_count or 0,
                u.candidates_token_count or 0,
                finish,
            )

        except (ServerError, ClientError) as e:
            if isinstance(e, ClientError) and e.code != 429:
                raise  # a different client error: show it, don't hide it
            wait = 10 * (attempt + 1)
            print(f"  limit or busy (code {e.code}), waiting {wait}s...")
            time.sleep(wait)
    return "", 0, 0, "SERVER_BUSY"


def extract_label(text):
    lines = text.strip().splitlines()
    last = lines[-1] if lines else ""
    for label in LABELS:
        if label.lower() in last.lower():
            return label
    return "UNKNOWN"


rows = []
for style in STYLES:
    for ticket, expected in TICKETS:
        text, tokens_in, tokens_out, finish = ask(build_prompt(style, ticket))
        predicted = extract_label(text)
        rows.append({
            "style": style,
            "ticket": ticket,
            "expected": expected,
            "predicted": predicted,
            "correct": 1 if predicted == expected else 0,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "finish_reason": finish,
            "raw_output": text.replace("\n", " | "),
        })
        print(f"{style:17} expected={expected:9} predicted={predicted}")
        time.sleep(1)  # be gentle with the free tier

with open("PromptLabresults.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("\nSUMMARY")
for style in STYLES:
    subset = [r for r in rows if r["style"] == style]
    accuracy = sum(r["correct"] for r in subset) / len(subset)
    tokens = sum(r["input_tokens"] + r["output_tokens"] for r in subset)
    print(f"{style:17} accuracy={accuracy:.0%}  total_tokens={tokens}")