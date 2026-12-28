from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
import streamlit as st
from openai import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)
from streamlit.testing.v1 import AppTest

from app.translate_app import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MODEL,
    MAX_INPUT_CHARS,
    TranslationIncompleteError,
    TranslationTruncatedError,
    error_message,
    plain_markdown,
    translate_with_openai,
)

APP_PATH = str(Path(__file__).parents[1] / "app" / "translate_app.py")
REQUEST = httpx.Request("POST", "https://example.test")


def make_chunk(content=None, finish_reason=None):
    choice = SimpleNamespace(
        delta=SimpleNamespace(content=content), finish_reason=finish_reason
    )
    return SimpleNamespace(choices=[choice])


def make_client(*pieces, finish_reason="stop"):
    chunks = [make_chunk(piece) for piece in pieces]
    chunks.append(make_chunk(finish_reason=finish_reason))
    chunks.append(SimpleNamespace(choices=[]))
    client = MagicMock()
    client.chat.completions.create.return_value = chunks
    return client


def status_error(error_class, status):
    response = httpx.Response(status, request=REQUEST)
    return error_class("failed", response=response, body=None)


def run_app(client, text="Hello"):
    with patch("openai.OpenAI", return_value=client):
        app = AppTest.from_file(APP_PATH, default_timeout=20).run()
        app.text_area[0].input(text)
        return app.button(key="translate").click().run()


def selected_languages(app):
    return app.selectbox(key="source").value, app.selectbox(key="target").value


def test_translation_is_streamed_in_pieces():
    client = make_client("Bon", "jour")

    result = translate_with_openai(
        client, "Hello", "English", "French", model="some-model"
    )

    assert list(result) == ["Bon", "jour"]
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == "some-model"
    assert request["stream"] is True
    prompt = request["messages"][-1]["content"]
    assert "from English to French" in prompt
    assert "Hello" in prompt


def test_truncated_translation_raises_after_partial_text():
    client = make_client("Bon", finish_reason="length")
    result = translate_with_openai(client, "Hello", "English", "French")

    assert next(result) == "Bon"
    with pytest.raises(TranslationTruncatedError):
        next(result)


@pytest.mark.parametrize(
    "error, expected",
    [
        (status_error(AuthenticationError, 401), "API key"),
        (status_error(RateLimitError, 429), "rate limit"),
        (status_error(NotFoundError, 404), "OPENAI_MODEL"),
        (status_error(PermissionDeniedError, 403), "OPENAI_MODEL"),
        (status_error(BadRequestError, 400), "OPENAI_MODEL"),
        (APIConnectionError(request=REQUEST), "connection"),
        (OpenAIError("other"), "translation failed"),
    ],
)
def test_error_message(error, expected):
    assert expected in error_message(error)


def test_app_shows_translation():
    app = run_app(make_client("Guten ", "Tag"))

    assert not app.exception
    assert "Guten Tag" in [item.value for item in app.markdown]


def test_app_uses_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "custom-model")
    client = make_client("Hallo")

    # Keep a local .env file from replacing the value set above.
    with patch("dotenv.load_dotenv"):
        run_app(client)

    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == "custom-model"


def test_app_warns_when_translation_is_cut_off():
    app = run_app(make_client("Guten", finish_reason="length"))

    assert not app.exception
    assert "cut off" in app.warning[0].value


def test_app_shows_friendly_api_error():
    client = MagicMock()
    client.chat.completions.create.side_effect = status_error(
        RateLimitError, 429
    )

    app = run_app(client)

    assert not app.exception
    assert "rate limit" in app.error[0].value


def test_app_keeps_partial_text_when_connection_drops():
    def dropped_stream():
        yield make_chunk("Guten")
        raise httpx.ReadError("connection lost")

    client = MagicMock()
    client.chat.completions.create.return_value = dropped_stream()

    app = run_app(client)

    assert not app.exception
    assert "Guten" in [item.value for item in app.markdown]
    assert "Could not reach OpenAI" in app.error[0].value


def test_swap_button_exchanges_languages():
    with patch("openai.OpenAI"):
        app = AppTest.from_file(APP_PATH, default_timeout=20).run()
        app.selectbox(key="source").select("Ukrainian").run()
        app.selectbox(key="target").select("English").run()

        app.button(key="swap").click().run()
        assert selected_languages(app) == ("English", "Ukrainian")

        app.button(key="swap").click().run()
        assert selected_languages(app) == ("Ukrainian", "English")


@pytest.mark.parametrize(
    "changed, language, expected",
    [
        ("source", "German", ("German", "English")),
        ("target", "English", ("German", "English")),
        ("target", "Polish", ("English", "Polish")),
    ],
)
def test_choosing_the_same_language_swaps_them(changed, language, expected):
    with patch("openai.OpenAI"):
        app = AppTest.from_file(APP_PATH, default_timeout=20).run()
        app.selectbox(key=changed).select(language).run()

    assert selected_languages(app) == expected


def test_swap_moves_translation_into_text_box():
    client = make_client("Guten ", "Tag")
    app = run_app(client)

    with patch("openai.OpenAI", return_value=client):
        app.button(key="swap").click().run()
        assert app.text_area(key="text").value == "Guten Tag"
        assert selected_languages(app) == ("German", "English")

        app.button(key="translate").click().run()

    prompt = client.chat.completions.create.call_args.kwargs["messages"][-1]
    assert "from German to English" in prompt["content"]
    assert "Guten Tag" in prompt["content"]


def test_swap_keeps_text_edited_after_translation():
    client = make_client("Guten Tag")
    app = run_app(client)

    with patch("openai.OpenAI", return_value=client):
        app.text_area(key="text").input("Something new")
        app.button(key="swap").click().run()

    assert app.text_area(key="text").value == "Something new"


def test_swap_keeps_text_when_translation_was_cut_off():
    client = make_client("Guten", finish_reason="length")
    app = run_app(client)

    with patch("openai.OpenAI", return_value=client):
        app.button(key="swap").click().run()

    assert app.text_area(key="text").value == "Hello"


def test_text_box_has_a_character_limit():
    with patch("openai.OpenAI"):
        app = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert app.text_area(key="text").max_chars == MAX_INPUT_CHARS


@pytest.mark.parametrize(
    "length, text_moves",
    [(MAX_INPUT_CHARS, True), (MAX_INPUT_CHARS + 1, False)],
)
def test_swap_respects_the_character_limit(length, text_moves):
    translation = "a" * length
    client = make_client(translation)
    app = run_app(client)

    with patch("openai.OpenAI", return_value=client):
        app.button(key="swap").click().run()

    assert not app.exception
    if text_moves:
        assert app.text_area(key="text").value == translation
        assert selected_languages(app) == ("German", "English")
    else:
        assert app.text_area(key="text").value == "Hello"
        assert selected_languages(app) == ("English", "German")
        assert "too long" in app.toast[0].value
        assert translation in [item.value for item in app.markdown]


@pytest.mark.parametrize(
    "pieces, finish_reason",
    [(["Bon"], "content_filter"), (["Bon"], None), ([], "stop")],
)
def test_incomplete_translation_shows_an_error(pieces, finish_reason):
    client = make_client(*pieces, finish_reason=finish_reason)
    result = translate_with_openai(client, "Hello", "English", "French")
    with pytest.raises(TranslationIncompleteError):
        list(result)

    app = run_app(client)
    assert not app.exception
    assert "complete translation" in app.error[0].value

    with patch("openai.OpenAI", return_value=client):
        app.button(key="swap").click().run()
    assert app.text_area(key="text").value == "Hello"


def test_second_swap_restores_the_original_text():
    client = make_client("Guten Tag")
    app = run_app(client)

    with patch("openai.OpenAI", return_value=client):
        app.button(key="swap").click().run()
        app.button(key="swap").click().run()

    assert app.text_area(key="text").value == "Hello"
    assert selected_languages(app) == ("English", "German")


def test_translation_is_hidden_when_a_language_changes():
    client = make_client("Guten Tag")
    app = run_app(client)

    with patch("openai.OpenAI", return_value=client):
        app.selectbox(key="target").select("Polish").run()

    assert "Guten Tag" not in [item.value for item in app.markdown]


def test_swap_works_before_the_first_run_has_finished():
    def stop_at_text_box(*args, **kwargs):
        st.stop()

    with patch("openai.OpenAI"):
        app = AppTest.from_file(APP_PATH, default_timeout=20)
        with patch("streamlit.text_area", stop_at_text_box):
            app.run()
        app.button(key="swap").click().run()

    assert not app.exception
    assert selected_languages(app) == ("German", "English")


@pytest.mark.parametrize(
    "model, limit, expected",
    [
        (DEFAULT_MODEL, "", DEFAULT_MAX_OUTPUT_TOKENS),
        ("other-model", "", None),
        ("other-model", "2000", 2000),
    ],
)
def test_output_limit(monkeypatch, model, limit, expected):
    monkeypatch.setenv("OPENAI_MODEL", model)
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", limit)
    client = make_client("Hallo")

    with patch("dotenv.load_dotenv"):
        run_app(client)

    request = client.chat.completions.create.call_args.kwargs
    assert request.get("max_completion_tokens") == expected


@pytest.mark.parametrize("limit", ["abc", "0", "-5"])
def test_invalid_output_limit_shows_an_error(monkeypatch, limit):
    monkeypatch.setenv("OPENAI_MAX_OUTPUT_TOKENS", limit)

    with patch("dotenv.load_dotenv"), patch("openai.OpenAI"):
        app = AppTest.from_file(APP_PATH, default_timeout=20).run()

    assert not app.exception
    assert "OPENAI_MAX_OUTPUT_TOKENS" in app.error[0].value


@pytest.mark.parametrize(
    "text, expected",
    [
        ("$5 or $10", r"\$5 or \$10"),
        ("# *Hi*", r"\# \*Hi\*"),
        ("one\ntwo", "one  \ntwo"),
        ("one\n\ntwo", "one\n\ntwo"),
        ("    indented", "\u00a0" * 4 + "indented"),
    ],
)
def test_plain_markdown(text, expected):
    assert plain_markdown(text) == expected


def test_translation_is_shown_as_written_and_swapped_unescaped():
    translation = "Kostet $5\noder $10"
    client = make_client(translation)
    app = run_app(client)
    shown = plain_markdown(translation)
    assert shown in [item.value for item in app.markdown]

    with patch("openai.OpenAI", return_value=client):
        app.run()
        assert shown in [item.value for item in app.markdown]
        app.button(key="swap").click().run()

    assert app.text_area(key="text").value == translation
