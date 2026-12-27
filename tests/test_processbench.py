import json

import httpx
import pytest

from verdicttree import prompts
from verdicttree.llm import ChatClient, Incomplete, LLMError
from verdicttree.processbench import first_error, score
from verdicttree.scripted import ScriptedChat


async def test_first_error():
    model = ScriptedChat()
    assert (await first_error(model, "Q", ["2 + 2 = 4", "4 + 3 = 8", "8 - 1 = 7"]))[0] == 1
    assert (await first_error(model, "Q", ["2 + 2 = 4", "4 * 3 = 12"]))[0] == -1


async def test_no_verdict_is_not_a_found_error():
    class Mumbling:
        async def chat(self, messages, **_):
            return ["Well, 1 + 1 ..."]

    assert (await first_error(Mumbling(), "Q", ["1 + 1 = 3"]))[0] is None


def test_score():
    result = score(labels=[0, 1, 2, 3, -1, -1], predictions=[0, 1, 0, None, -1, 2])
    assert result["error_accuracy"] == 50 and result["correct_accuracy"] == 50 and result["f1"] == 50
    assert result["no_verdict"] == pytest.approx(100 / 6)
    assert score([0, -1], [None, None])["f1"] == 0


def client(handler, **options) -> ChatClient:
    chat = ChatClient("http://test/v1", "m", **options)
    chat._http = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test/v1/")
    return chat


def choice(text, reason="stop"):
    return {"message": {"content": text}, "finish_reason": reason}


async def test_client_drops_what_was_cut_off_and_the_thoughts():
    def handler(request):
        assert request.url.path == "/v1/chat/completions" and json.loads(request.content)["n"] == 3
        texts = [choice("<think>hm</think>\nyes"), choice("half a", "length"), choice("no")]
        return httpx.Response(200, json={"choices": texts})

    assert await client(handler).chat(prompts.reward("Q", [], "s"), n=3) == ["yes", "no"]
    with pytest.raises(Incomplete):
        await client(lambda _: httpx.Response(200, json={"choices": [choice("cut", "length")]})).chat([])


async def test_client_retries_only_what_can_heal(monkeypatch):
    monkeypatch.setattr("verdicttree.llm.random.uniform", lambda *_: 0)
    calls = []

    def flaky(_):
        calls.append(1)
        return httpx.Response(503) if len(calls) < 3 else httpx.Response(200, json={"choices": [choice("ok")]})

    assert await client(flaky).chat([]) == ["ok"] and len(calls) == 3

    def refuse(_):
        calls.append(1)
        return httpx.Response(400, text="too long")

    calls.clear()
    with pytest.raises(LLMError, match="too long"):
        await client(refuse).chat([])
    assert len(calls) == 1
