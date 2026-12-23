import os

# Importing the app needs a key to be set. The tests never contact OpenAI.
# This file also lets a plain `pytest` find the `app` package.
os.environ.setdefault("OPENAI_API_KEY", "test-key")
