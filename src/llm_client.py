import os
import sys
import time
from pathlib import Path

# Add the main project folder to Python's import path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import mock_llm


BASE_DIR = Path(__file__).resolve().parent.parent

LLM_MODE = os.getenv("LLM_MODE", "mock").lower()

MODEL = "mock-model"

BASE_DELAY = 0.05
MAX_RETRIES = 3


def chat(messages, max_tokens=500):

    if LLM_MODE == "mock":
        post_function = mock_llm.post
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer offline-test-token",
            "Content-Type": "application/json",
        }

    else:
        import requests

        url = os.getenv(
            "LLM_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )

        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise ValueError("LLM_API_KEY is missing.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        post_function = requests.post

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):

        try:
            response = post_function(
                url,
                headers=headers,
                json=payload,
                timeout=60
            )

            if response.status_code == 429:

                if attempt < MAX_RETRIES:
                    delay = BASE_DELAY * (2 ** attempt)
                    time.sleep(delay)
                    continue

                raise RuntimeError("Rate limit retries exhausted.")

            if response.status_code == 401:
                raise RuntimeError("Authentication failed: HTTP 401.")

            if response.status_code == 404:
                raise RuntimeError("Endpoint not found: HTTP 404.")

            if response.status_code != 200:
                raise RuntimeError(
                    f"LLM request failed: HTTP {response.status_code}"
                )

            result = response.json()

            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                raise RuntimeError(
                    "Response was truncated because max_tokens was too small."
                )

            return choice["message"]["content"]

        except RuntimeError:
            raise

        except Exception as error:
            raise RuntimeError(
                f"LLM communication error: {error}"
            ) from error

    raise RuntimeError("LLM request failed after retries.")


if __name__ == "__main__":

    if LLM_MODE == "mock":
        mock_llm.reset()

    messages = [
        {
            "role": "system",
            "content": "You are a simple assistant."
        },
        {
            "role": "user",
            "content": "Hello"
        }
    ]

    answer = chat(messages)

    print("LLM CLIENT TEST")
    print("Response:", answer)
    print("LLM Mode:", LLM_MODE)