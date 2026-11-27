
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

# Try models in order
MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

def ask_ai_safe(prompt):

    for model in MODELS:
        for attempt in range(2):

            try:
                print(f"\nUsing model: {model}")

                response = client.models.generate_content(
                    model=model,
                    contents=prompt
                )

                return response.text or "No response generated."

            except errors.APIError as e:
                print(f"API error with {model}: {e}")

                if attempt == 0:
                    print("Retrying in 3 seconds...")
                    time.sleep(3)
                else:
                    print(f"Failed with {model}. Moving to next model.")

            except Exception as e:
                print(f"Unexpected error: {e}")
                break

    return "Gemini is temporarily unavailable. Please try again later."
