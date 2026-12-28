import logging
import os
import re
import string

import httpx
import streamlit as st
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

logger = logging.getLogger(__name__)

# Supported languages and codes for UI display
LANGUAGES = {
    "German": "de",
    "English": "en",
    "Greek": "el",
    "Spanish": "es",
    "French": "fr",
    "Italian": "it",
    "Polish": "pl",
    "Portuguese": "pt",
    "Romanian": "ro",
    "Dutch": "nl",
    "Ukrainian": "uk",
}

DEFAULT_MODEL = "gpt-6-luna"
# Upper limit for one response of the default model. Reasoning models also
# spend part of it on reasoning, so it is well above the length of a typical
# translation. Other models may reject a limit this high.
DEFAULT_MAX_OUTPUT_TOKENS = 16000
MAX_INPUT_CHARS = 5000

load_dotenv(override=True)
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    st.error(
        "Please set your OpenAI API key in the environment "
        "variable `OPENAI_API_KEY`."
    )
    st.stop()

model_name = os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
max_output_tokens = os.getenv("OPENAI_MAX_OUTPUT_TOKENS")
if max_output_tokens:
    try:
        max_output_tokens = int(max_output_tokens)
    except ValueError:
        max_output_tokens = 0
    if max_output_tokens < 1:
        st.error("`OPENAI_MAX_OUTPUT_TOKENS` must be a positive whole number.")
        st.stop()
elif model_name == DEFAULT_MODEL:
    max_output_tokens = DEFAULT_MAX_OUTPUT_TOKENS
client = OpenAI(api_key=openai_api_key)


class TranslationTruncatedError(Exception):
    """The model stopped at the output limit before finishing."""


class TranslationIncompleteError(Exception):
    """The model returned no text or stopped early for another reason."""


def translate_with_openai(
    client,
    text,
    source_lang,
    target_lang,
    model=DEFAULT_MODEL,
    max_output_tokens=None,
):
    """Yield the translation piece by piece as the model produces it.

    Without `max_output_tokens`, the model's own limit applies.
    """
    prompt = (
        f"Translate the following text from {source_lang} to "
        f"{target_lang}. Reply with the translation only:\n\n"
        f"{text}"
    )

    options = {}
    if max_output_tokens:
        options["max_completion_tokens"] = max_output_tokens
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that translates text.",
            },
            {"role": "user", "content": prompt},
        ],
        stream=True,
        **options,
    )
    finish_reason = None
    has_text = False
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            has_text = has_text or bool(choice.delta.content.strip())
            yield choice.delta.content
        finish_reason = choice.finish_reason or finish_reason

    if finish_reason == "length":
        raise TranslationTruncatedError
    if finish_reason != "stop" or not has_text:
        raise TranslationIncompleteError(f"Finish reason: {finish_reason}")


def plain_markdown(text):
    """Escape text so that Markdown shows it exactly as written.

    Otherwise line breaks and characters such as "#" and "*" disappear.
    """
    text = re.sub(f"([{re.escape(string.punctuation)}])", r"\\\1", text)
    # Markdown drops leading spaces, or turns them into a code block.
    text = re.sub(
        r"^[ \t]+",
        lambda match: "\u00a0" * len(match.group().expandtabs(4)),
        text,
        flags=re.MULTILINE,
    )
    # Two spaces before a line break keep it.
    return re.sub(r"(?<!\n)\n(?!\n)", "  \n", text)


def error_message(error):
    """Return a message for the user that explains an OpenAI error."""
    if isinstance(error, AuthenticationError):
        return "OpenAI rejected the API key. Please check `OPENAI_API_KEY`."
    if isinstance(error, RateLimitError):
        return (
            "The OpenAI rate limit or quota was reached. "
            "Please try again later or check your plan."
        )
    if isinstance(error, (NotFoundError, PermissionDeniedError)):
        return "The model is not available. Please check `OPENAI_MODEL`."
    if isinstance(error, BadRequestError):
        return (
            "The model rejected the request. Please check `OPENAI_MODEL` and "
            "`OPENAI_MAX_OUTPUT_TOKENS`, or try a shorter text."
        )
    if isinstance(error, (APIConnectionError, httpx.TransportError)):
        return "Could not reach OpenAI. Please check your connection."
    return "The translation failed. Please try again."


st.title("🦜 RealTime AI Translator 🌐")

st.markdown(
    f"Translate text between {len(LANGUAGES)} European languages using AI."
)


def current_result():
    """Return the last translation if it fits the text and languages."""
    state = st.session_state
    result = state.result
    if result and (result["text"], result["source"], result["target"]) == (
        state.text,
        state.source,
        state.target,
    ):
        return result
    return None


def swap_languages():
    """Swap the languages and move the translation into the text box."""
    state = st.session_state
    # There is no current result if the text was edited after it was
    # translated, so the user's new text is not lost.
    result = current_result()
    if result:
        if len(result["translation"]) > MAX_INPUT_CHARS:
            st.toast(
                "The translation is too long to translate back. "
                f"The limit is {MAX_INPUT_CHARS} characters."
            )
            return
        # Keep the original as the result, so a second swap restores it.
        state.result = {
            "text": result["translation"],
            "translation": result["text"],
            "source": result["target"],
            "target": result["source"],
        }
        state.text = result["translation"]
    state.source, state.target = state.target, state.source
    state.previous_source = state.source
    state.previous_target = state.target


def keep_languages_different(changed, other):
    """Swap the languages if the user picks the same one twice."""
    state = st.session_state
    if state[changed] == state[other]:
        state[other] = state[f"previous_{changed}"]
    state.previous_source = state.source
    state.previous_target = state.target


for name, default in [("source", "English"), ("target", "German")]:
    st.session_state.setdefault(name, default)
    st.session_state.setdefault(f"previous_{name}", default)
# The callbacks read these, and can run before the first run has finished.
st.session_state.setdefault("text", "")
st.session_state.setdefault("result", None)

source_column, swap_column, target_column = st.columns(
    [6, 1, 6], vertical_alignment="bottom"
)
with source_column:
    source_language = st.selectbox(
        "Source Language",
        list(LANGUAGES),
        key="source",
        on_change=keep_languages_different,
        args=("source", "target"),
    )
with swap_column:
    st.button(
        "⇄",
        key="swap",
        help="Swap languages and text",
        on_click=swap_languages,
        use_container_width=True,
    )
with target_column:
    target_language = st.selectbox(
        "Target Language",
        list(LANGUAGES),
        key="target",
        on_change=keep_languages_different,
        args=("target", "source"),
    )

text_to_translate = st.text_area(
    "Enter text to translate",
    height=150,
    key="text",
    max_chars=MAX_INPUT_CHARS,
    # Streamlit ignores a paste that goes over the limit, so show it here.
    placeholder=f"Up to {MAX_INPUT_CHARS} characters",
)

if st.button("Translate", key="translate"):
    st.session_state.result = None
    if not text_to_translate.strip():
        st.warning("Please enter some text to translate.")
    elif source_language == target_language:
        st.info(
            "Source and target languages are the same. "
            "No translation needed."
        )
        st.markdown(plain_markdown(text_to_translate))
    else:
        st.subheader("Translation")
        output = st.empty()
        translation = ""
        try:
            with st.spinner("Translating..."):
                for piece in translate_with_openai(
                    client=client,
                    text=text_to_translate,
                    source_lang=source_language,
                    target_lang=target_language,
                    model=model_name,
                    max_output_tokens=max_output_tokens,
                ):
                    translation += piece
                    output.markdown(plain_markdown(translation))
            st.session_state.result = {
                "text": text_to_translate,
                "translation": translation.strip(),
                "source": source_language,
                "target": target_language,
            }
        except TranslationTruncatedError:
            st.warning(
                "The translation was cut off because it is too long. "
                "Please split the text into smaller parts."
            )
        except TranslationIncompleteError:
            logger.exception("The model did not finish the translation")
            st.error(
                "The model did not return a complete translation. "
                "Please try again or change the text."
            )
        except (OpenAIError, httpx.TransportError) as error:
            logger.exception("Translation request failed")
            st.error(error_message(error))
elif result := current_result():
    st.subheader("Translation")
    st.markdown(plain_markdown(result["translation"]))
