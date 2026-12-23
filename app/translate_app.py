import logging
import os

import httpx
import streamlit as st
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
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
# Upper limit for one response. Reasoning models also spend part of it on
# reasoning, so it is well above the length of a typical translation.
MAX_OUTPUT_TOKENS = 16000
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
client = OpenAI(api_key=openai_api_key)


class TranslationTruncatedError(Exception):
    """The model stopped at the output limit before finishing."""


def translate_with_openai(
    client, text, source_lang, target_lang, model=DEFAULT_MODEL
):
    """Yield the translation piece by piece as the model produces it."""
    prompt = (
        f"Translate the following text from {source_lang} to "
        f"{target_lang}. Reply with the translation only:\n\n"
        f"{text}"
    )

    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that translates text.",
            },
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        stream=True,
    )
    finish_reason = None
    for chunk in stream:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.delta.content:
            yield choice.delta.content
        finish_reason = choice.finish_reason or finish_reason

    if finish_reason == "length":
        raise TranslationTruncatedError


def error_message(error):
    """Return a message for the user that explains an OpenAI error."""
    if isinstance(error, AuthenticationError):
        return "OpenAI rejected the API key. Please check `OPENAI_API_KEY`."
    if isinstance(error, RateLimitError):
        return (
            "The OpenAI rate limit or quota was reached. "
            "Please try again later or check your plan."
        )
    if isinstance(error, (APIConnectionError, httpx.TransportError)):
        return "Could not reach OpenAI. Please check your connection."
    return "The translation failed. Please try again."


st.title("🦜 RealTime AI Translator 🌐")

st.markdown(
    f"Translate text between {len(LANGUAGES)} European languages using AI."
)


def swap_languages():
    """Swap the languages and move the translation into the text box."""
    state = st.session_state
    # Skip this if the text was edited after it was translated, so that
    # the user's new text is not lost.
    if state.translation and state.text == state.translated_text:
        if len(state.translation) > MAX_INPUT_CHARS:
            st.toast(
                "The translation is too long to translate back. "
                f"The limit is {MAX_INPUT_CHARS} characters."
            )
            return
        state.text = state.translation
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

source_column, swap_column, target_column = st.columns(
    [10, 1, 10], vertical_alignment="bottom"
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

# Callbacks run before this line, so they still see the last translation.
st.session_state.translation = ""
st.session_state.translated_text = ""

if st.button("Translate", key="translate"):
    if not text_to_translate.strip():
        st.warning("Please enter some text to translate.")
    elif source_language == target_language:
        st.info(
            "Source and target languages are the same. "
            "No translation needed."
        )
        st.write(text_to_translate)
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
                ):
                    translation += piece
                    output.markdown(translation)
            st.session_state.translation = translation.strip()
            st.session_state.translated_text = text_to_translate
        except TranslationTruncatedError:
            st.warning(
                "The translation was cut off because it is too long. "
                "Please split the text into smaller parts."
            )
        except (OpenAIError, httpx.TransportError) as error:
            logger.exception("Translation request failed")
            st.error(error_message(error))
