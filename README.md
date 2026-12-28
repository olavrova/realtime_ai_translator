# Multilingual Translation App

## Overview

This application enables translation of text between 11 European languages using OpenAI's GPT models.
Languages supported: German (de), English (en), Greek (el), Spanish (es), French (fr), Italian (it), Polish (pl), Portuguese (pt), Romanian (ro), Dutch (nl), Ukrainian (uk).

The app provides a simple web UI built with Streamlit, allowing users to select source and target languages, input text, and get AI-powered translations.
![img.png](img.png)

---

## Features

- Translate between any pair of the supported 11 languages
- Swap the languages with one click and translate the result straight back
- Context-aware, fluent translations using OpenAI GPT models
- Translations appear in real time as the model generates them
- Up to 5,000 characters per translation, with a live counter
- Clear messages for API errors and for translations that are cut off
- Lightweight and easy-to-use web interface
- Runs locally or deployable on cloud platforms

---

## Architecture

- **Frontend:** Streamlit app
- **Backend:** Calls OpenAI API for translations
- **Deployment:** Local or cloud with Python 3.8+ environment

Data flow:

1. User selects source and target languages and enters text.
2. App sends a prompt to OpenAI GPT to perform translation.
3. The translated text is streamed to the UI as it is generated.

---

## Setup and Run Locally

### Prerequisites

- Python 3.12 or newer
- OpenAI API key (sign up at [OpenAI](https://platform.openai.com/))

### Installation

You can run the app locally by following these steps:
```bash
git clone https://github.com/olavrova/realtime_ai_translator.git
cd realtime_ai_translator
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key"   # Windows: set OPENAI_API_KEY=your_api_key
streamlit run app/translate_app.py
```

The app uses `gpt-6-luna` by default. To use another chat model, set `OPENAI_MODEL`
in the environment or in a `.env` file.

With the default model, one response is limited to 16,000 tokens. Other models use their
own limit, unless you set `OPENAI_MAX_OUTPUT_TOKENS`.

Open your browser at http://localhost:8501 and start translating!

### Run for free with a local model

The app also works with [Ollama](https://ollama.com), which runs models on your own
computer. You don't need an OpenAI account, and your text stays on your machine.

1. Install Ollama and download a model:
   ```bash
   ollama pull llama3.2
   ```
2. Create a `.env` file in the project folder:
   ```
   OPENAI_BASE_URL=http://localhost:11434/v1
   OPENAI_MODEL=llama3.2
   OPENAI_API_KEY=ollama
   ```
   Ollama ignores the key, but the app needs a value to start.
3. Start the app:
   ```bash
   streamlit run app/translate_app.py
   ```

`llama3.2` is small, so it is best for trying out the app. It handled English and
German well in a quick check, but its Polish and Ukrainian translations were poor.
Use a larger model for those languages.

## Potential Risks and Ethical Considerations

Translation Accuracy: AI translations may have errors or misinterpret context; not recommended for legal or critical documents without review.

Bias: AI models may reflect biases present in training data affecting translations.

Data Privacy: User inputs are sent to OpenAI servers; avoid sensitive/confidential data or ensure compliance with privacy policies.

Dependency: App depends on external API availability and may incur usage costs. Big volumes of requests could lead to rate limiting or increased costs.

## Scalability Considerations

- **API Rate Limits & Quotas:**  
  OpenAI API has usage limits and rate quotas. For heavy traffic, plan for batching requests or acquiring higher quota plans.
  To avoid limits also consider to use other models (see Way to improve the app section below).

- **Cost Management:**  
  Translation via GPT models incurs cost per token. Monitor usage and optimize prompt length to reduce expenses.

- **Concurrent Users:**  
  Streamlit is designed for light to medium traffic. For higher concurrency, consider deploying behind a scalable web server or using serverless/cloud functions.

- **Caching Translations:**  
  Implement caching (e.g., Redis, in-memory) for repeated translations to reduce API calls and improve latency.

- **Load Balancing & Horizontal Scaling:**  
  Deploy multiple app instances behind load balancers to distribute user requests efficiently.

- **Fallback Mechanisms:**  
  Design fallback or queue systems to handle API downtime or throttling gracefully, ensuring user experience continuity.

- **Asynchronous Processing:**  
  For bulk or long-running translations, consider asynchronous jobs or background workers to offload processing.

Adding these considerations helps ensure the app can grow and serve more users reliably without degrading performance or incurring unexpected costs.

## Way to improve the app
- **Hybrid Approach with Open-Source Models:**  
  Combine OpenAI with open-source models like [MarianMT](https://huggingface.co/Helsinki-NLP), [M2M100](https://huggingface.co/facebook/m2m100_418M), or [NLLB](https://huggingface.co/facebook/nllb-200-distilled-600M) for less frequent or less complex translations.

### License

This project uses OpenAI API under its terms of service. The app code is licensed under MIT License.

