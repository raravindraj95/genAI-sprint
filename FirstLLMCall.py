from google import genai
from google.genai import types

client = genai.Client()

prompt = "Give me a two one-line slogan for a Python automation tool."

for temp in [ 0.0, 0.7, 1.5]:
        print(f"---- Temperature : {temp} ----")
        for run in range(2):
            r = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temp, max_output_tokens=300),
            )
            print(r.text.strip())
            print("TEXT:", repr(r.text))
            print("FINISH REASON:", r.candidates[0].finish_reason if r.candidates else "no candidates")
            print("PROMPT FEEDBACK:", r.prompt_feedback)
            print("USAGE:", r.usage_metadata)

            # Findings: Temperature and Token Limits

            # Temperature controls response variety. Lower values produce more consistent answers,
            # while higher values generate more diverse responses.

            # Temperature 0.0 does not guarantee identical outputs. Even with the same prompt so exact outputs should be validated

            # max_output_tokens sets a hard limit on response length. If the limit is too low, the API may #return an incomplete response
            # The finish_reason = MAX_TOKENS #indicates that the output was truncated.

            # Always check finish_reason and token usage. Truncated responses can cause downstream #issues, such as JSON parsing failures.
            # usage_metadata provides token consumption details, #including prompt tokens and completion tokens.
