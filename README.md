# llmcache

[![CI](https://github.com/zips/llmcache/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/llmcache/actions/workflows/ci.yml)

Cache LLM calls on disk so the same prompt is never paid for twice.

While you develop, run tests and re-run evaluations, most model calls repeat earlier ones exactly. Every repeat costs money and a few seconds. llmcache wraps the function that calls the model: the first call goes to the API, and identical calls after that return the stored answer instantly, even after a restart. One decorator, one SQLite file. Python, standard library only.

```python
from llmcache import Cache

cache = Cache("llm-cache.sqlite")

@cache
def ask(model, messages, temperature=0):
    response = client.chat.completions.create(model=model, messages=messages, temperature=temperature)
    return response.model_dump()

ask("my-model", messages)   # calls the API
ask("my-model", messages)   # instant, free
```

## Install

```bash
pip install git+https://github.com/zips/llmcache
```

Or copy `src/llmcache.py` into your project. It has no dependencies.

## Use

It works on any function, with any provider, sync or async. The key is the function plus all of its arguments, so a different model, message or temperature is a different entry.

```python
cache = Cache("~/.cache/my-app/llm.sqlite", ttl=7 * 24 * 3600)   # entries expire after a week

@cache(ignore=["timeout"])                       # arguments that do not change the answer
async def ask(model, messages, timeout=30): ...

@cache(when=lambda a: a["temperature"] == 0)     # only cache deterministic calls
def complete(prompt, temperature=0): ...

@cache(ttl=3600, name="embed-v2")                # per-function expiry and a stable name
def embed(text): ...
```

| Option | Meaning |
| --- | --- |
| `ttl` | Seconds an entry stays valid. On `Cache(...)` it is the default; on the decorator it applies to one function |
| `ignore` | Argument names left out of the key, such as `timeout` or a request id |
| `when` | A function of the arguments. The call is cached only when it returns true |
| `name` | The name entries are stored under. Set it if you may rename or move the function, or the old entries stop matching |

Check what it is doing:

```python
cache.stats()                  # {"entries": 412, "characters": 903211, "hits": 388, "misses": 24, "by_name": {...}}
cache.clear(name="embed-v2")   # one function's entries
cache.clear(older_than=86400)  # everything older than a day
cache.clear()                  # everything
```

From a shell:

```console
$ llmcache stats llm-cache.sqlite
412 entries, 903211 characters stored
     388  app.ask
      24  embed-v2
$ llmcache clear llm-cache.sqlite --older-than 86400
removed 97 entries
```

## Good to know

- **Return plain data.** Results are stored as JSON, so return `response.model_dump()`, a dict, a list or a string, not the SDK's response object. If the result cannot be stored you get a clear error, not a silent miss.
- **Errors are never cached.** A call that raises runs again next time.
- **Arguments must be plain data too**: strings, numbers, lists, dicts, dataclasses, or objects with `model_dump()`. Pass the client some other way, or list it in `ignore`.
- **Positional, keyword and default arguments are treated alike.** `ask("m", msgs)` and `ask(model="m", messages=msgs, temperature=0)` are the same entry.
- It is safe to share one `Cache` between threads.

## Limits

- A cached answer is the same answer every time. For calls where you want variety (temperature above zero), use `when` to skip them.
- It matches exact arguments. A prompt that differs by one space is a new call. There is no similarity matching.
- The file holds your prompts and the model's answers in plain text. Keep it out of version control and treat it like your logs.
- If two identical calls start at the same moment, both go to the API; the cache does not make one wait for the other.
- When the model or your prompt template changes meaning without changing arguments, clear the cache or change `name`.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
