import asyncio
import dataclasses
import threading

import pytest

import llmcache
from llmcache import Cache, make_key


@pytest.fixture
def cache(tmp_path):
    cache = Cache(str(tmp_path / "nested" / "cache.sqlite"))
    yield cache
    cache.close()


def counted(cache, **options):
    """A fake model call that counts how often it really ran."""
    calls = []

    @cache(**options)
    def ask(model, messages, temperature=0, timeout=30):
        calls.append(model)
        return {"text": f"{model}:{messages[-1]['content']}", "n": len(calls)}

    return ask, calls


def test_identical_calls_run_once(cache):
    ask, calls = counted(cache)
    messages = [{"role": "user", "content": "hi"}]
    first = ask("m1", messages)
    assert ask("m1", messages) == first == {"text": "m1:hi", "n": 1}
    assert ask("m1", messages=messages, temperature=0) == first, "positional, keyword and default arguments are the same call"
    assert len(calls) == 1
    assert (cache.hits, cache.misses) == (2, 1)


def test_any_difference_in_arguments_is_a_different_call(cache):
    ask, calls = counted(cache)
    ask("m1", [{"role": "user", "content": "hi"}])
    ask("m2", [{"role": "user", "content": "hi"}])
    ask("m1", [{"role": "user", "content": "hi!"}])
    ask("m1", [{"role": "user", "content": "hi"}], temperature=0.7)
    assert len(calls) == 4


def test_results_survive_a_restart(tmp_path):
    path = str(tmp_path / "cache.sqlite")
    first = Cache(path)
    ask, calls = counted(first, name="ask")
    ask("m1", [{"role": "user", "content": "hi"}])
    first.close()

    second = Cache(path)
    ask_again, calls_again = counted(second, name="ask")
    assert ask_again("m1", [{"role": "user", "content": "hi"}])["n"] == 1
    assert calls_again == [] and second.hits == 1
    second.close()


def test_ignored_arguments_do_not_change_the_key(cache):
    ask, calls = counted(cache, ignore=["timeout"])
    ask("m1", [{"role": "user", "content": "hi"}], timeout=10)
    ask("m1", [{"role": "user", "content": "hi"}], timeout=60)
    assert len(calls) == 1


def test_when_decides_what_is_cached(cache):
    ask, calls = counted(cache, when=lambda a: a["temperature"] == 0)
    for _ in range(2):
        ask("m1", [{"role": "user", "content": "hi"}], temperature=0.9)
    for _ in range(2):
        ask("m1", [{"role": "user", "content": "hi"}])
    assert len(calls) == 3, "creative calls always run; deterministic ones run once"
    assert cache.stats()["entries"] == 1


def test_entries_expire(tmp_path):
    now = [1000.0]
    cache = Cache(str(tmp_path / "c.sqlite"), ttl=60, clock=lambda: now[0])
    ask, calls = counted(cache)
    ask("m1", [{"role": "user", "content": "hi"}])
    now[0] += 59
    ask("m1", [{"role": "user", "content": "hi"}])
    assert len(calls) == 1
    now[0] += 2
    ask("m1", [{"role": "user", "content": "hi"}])
    assert len(calls) == 2

    quick, quick_calls = counted(cache, ttl=5, name="quick")
    quick("m", [{"role": "user", "content": "x"}])
    now[0] += 6
    quick("m", [{"role": "user", "content": "x"}])
    assert len(quick_calls) == 2, "a per-function ttl overrides the cache's"
    cache.close()


def test_async_functions_are_cached(cache):
    calls = []

    @cache
    async def ask(prompt):
        calls.append(prompt)
        return prompt.upper()

    assert asyncio.run(ask("hi")) == "HI"
    assert asyncio.run(ask("hi")) == "HI"
    assert calls == ["hi"]


def test_keys_are_stable_and_handle_common_objects():
    @dataclasses.dataclass
    class Settings:
        model: str
        top_p: float = 1.0

    class Pydanticish:
        def model_dump(self):
            return {"role": "user", "content": "hi"}

    assert make_key("f", {"a": 1, "b": 2}) == make_key("f", {"b": 2, "a": 1})
    assert make_key("f", {"a": 1}) != make_key("g", {"a": 1})
    assert make_key("f", {"s": Settings("m")}) == make_key("f", {"s": {"model": "m", "top_p": 1.0}})
    assert make_key("f", {"m": [Pydanticish()]}) == make_key("f", {"m": [{"role": "user", "content": "hi"}]})
    assert make_key("f", {"tags": {"b", "a"}}) == make_key("f", {"tags": {"a", "b"}})
    assert make_key("f", {"image": b"abc"}) != make_key("f", {"image": b"abd"})
    assert len(make_key("f", {})) == 64
    with pytest.raises(TypeError, match="cannot build a cache key from object"):
        make_key("f", {"client": object()})


def test_results_that_are_not_json_are_refused_clearly(cache):
    @cache
    def ask(prompt):
        return object()

    with pytest.raises(TypeError, match="cannot be stored as JSON"):
        ask("hi")
    assert cache.stats()["entries"] == 0


def test_errors_are_not_cached(cache):
    attempts = []

    @cache
    def ask(prompt):
        attempts.append(prompt)
        if len(attempts) == 1:
            raise RuntimeError("rate limited")
        return "ok"

    with pytest.raises(RuntimeError):
        ask("hi")
    assert ask("hi") == "ok" and len(attempts) == 2


def test_stats_and_clear(tmp_path):
    now = [0.0]
    cache = Cache(str(tmp_path / "c.sqlite"), clock=lambda: now[0])
    ask, _ = counted(cache, name="ask")
    embed = cache(name="embed")(lambda text: [0.1, 0.2])
    ask("m", [{"role": "user", "content": "old"}])
    embed("old")
    now[0] = 500
    ask("m", [{"role": "user", "content": "new"}])
    stats = cache.stats()
    assert stats["entries"] == 3 and stats["by_name"] == {"ask": 2, "embed": 1} and stats["characters"] > 0
    assert cache.clear(older_than=100) == 2
    assert cache.clear(name="embed") == 0
    assert cache.clear() == 1 and cache.stats()["entries"] == 0
    cache.close()


def test_threads_can_share_a_cache(cache):
    ask, calls = counted(cache)
    threads = [threading.Thread(target=ask, args=(f"m{i % 5}", [{"role": "user", "content": "hi"}])) for i in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert cache.stats()["entries"] == 5 and cache.hits + cache.misses == 40


def test_command(tmp_path, capsys):
    path = str(tmp_path / "c.sqlite")
    cache = Cache(path)
    cache(name="ask")(lambda prompt: "answer")("hi")
    cache.close()

    assert llmcache.main(["stats", path]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1 entries, 8 characters stored") and "1  ask" in out
    assert llmcache.main(["clear", path, "--name", "other"]) == 0
    assert "removed 0 entries" in capsys.readouterr().out
    assert llmcache.main(["clear", path, "--older-than", "0"]) == 0
    assert "removed 1 entries" in capsys.readouterr().out
    assert llmcache.main(["stats", str(tmp_path / "missing.sqlite")]) == 1
    for bad in ([], ["stats"], ["nope", path], ["stats", path, "--name", "x"], ["clear", path, "--older-than", "soon"], ["clear", path, "--name"]):
        assert llmcache.main(bad) == 2
