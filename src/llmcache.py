"""llmcache: cache LLM calls on disk so the same prompt is never paid for twice.

While you develop, test and re-run evaluations, most model calls repeat
earlier ones exactly. Each repeat costs money and seconds. Wrap the function
that calls the model and identical calls return the stored answer instead.

    from llmcache import Cache

    cache = Cache("llm-cache.sqlite")

    @cache
    def ask(model, messages, temperature=0):
        return client.chat.completions.create(model=model, messages=messages, temperature=temperature).model_dump()

The cache is one SQLite file. Standard library only.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import json
import os
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Iterable

__version__ = "0.1.0"


def _plain(value: Any) -> Any:
    """Turn common objects into JSON so they can be part of a cache key."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    for method in ("model_dump", "dict", "to_dict"):
        convert = getattr(value, method, None)
        if callable(convert):
            return convert()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": hashlib.sha256(value).hexdigest()}
    raise TypeError(f"cannot build a cache key from {type(value).__name__}; pass plain data, or exclude the argument with ignore=")


def make_key(name: str, arguments: dict[str, Any]) -> str:
    """A stable fingerprint of a call: the same function and arguments always give the same key."""
    text = json.dumps([name, arguments], sort_keys=True, default=_plain, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Cache:
    """A cache of call results in one SQLite file.

    path  where to keep it; ":memory:" keeps it for this process only
    ttl   seconds an entry stays valid, or None to keep it until cleared
    """

    def __init__(self, path: str = "llm-cache.sqlite", ttl: float | None = None, clock: Callable[[], float] = time.time) -> None:
        self.path = os.path.expanduser(path)
        self.ttl = ttl
        self.clock = clock
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        folder = os.path.dirname(self.path)
        if folder and self.path != ":memory:":
            os.makedirs(folder, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        with self._lock, self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, name TEXT NOT NULL, value TEXT NOT NULL, created REAL NOT NULL)")

    # Reading and writing single entries

    def get(self, key: str, ttl: float | None = None) -> tuple[bool, Any]:
        """Return (found, value). An entry older than the time-to-live counts as not found."""
        with self._lock:
            row = self._db.execute("SELECT value, created FROM entries WHERE key = ?", (key,)).fetchone()
        limit = self.ttl if ttl is None else ttl
        if row is None or (limit is not None and self.clock() - row[1] > limit):
            return False, None
        return True, json.loads(row[0])

    def set(self, key: str, value: Any, name: str = "") -> None:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except TypeError as error:
            raise TypeError(f"the result of {name or 'this call'} cannot be stored as JSON ({error}); return plain data, for example response.model_dump()") from None
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO entries (key, name, value, created) VALUES (?, ?, ?, ?)", (key, name, text, self.clock()))

    # The decorator

    def __call__(self, fn: Callable | None = None, *, ttl: float | None = None, ignore: Iterable[str] = (), when: Callable[[dict[str, Any]], bool] | None = None, name: str | None = None):
        """Cache a function's results by its arguments.

        ttl     a time-to-live for this function, overriding the cache's
        ignore  argument names that do not change the answer, such as "timeout"
        when    a function of the arguments; the call is cached only if it returns True,
                for example ``when=lambda a: a.get("temperature", 0) == 0``
        name    the name stored with entries; defaults to the function's own
        """
        ignored = set(ignore)

        def decorate(target: Callable) -> Callable:
            label = name or f"{target.__module__}.{target.__qualname__}"
            signature = inspect.signature(target)

            def lookup(args: tuple, kwargs: dict) -> tuple[str | None, bool, Any]:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                arguments = dict(bound.arguments)
                if when is not None and not when(arguments):
                    return None, False, None
                key = make_key(label, {k: v for k, v in arguments.items() if k not in ignored})
                found, value = self.get(key, ttl)
                with self._lock:
                    if found:
                        self.hits += 1
                    else:
                        self.misses += 1
                return key, found, value

            if inspect.iscoroutinefunction(target):

                @functools.wraps(target)
                async def async_wrapper(*args, **kwargs):
                    key, found, value = lookup(args, kwargs)
                    if found:
                        return value
                    result = await target(*args, **kwargs)
                    if key is not None:
                        self.set(key, result, label)
                    return result

                return async_wrapper

            @functools.wraps(target)
            def wrapper(*args, **kwargs):
                key, found, value = lookup(args, kwargs)
                if found:
                    return value
                result = target(*args, **kwargs)
                if key is not None:
                    self.set(key, result, label)
                return result

            return wrapper

        return decorate(fn) if callable(fn) else decorate

    # Housekeeping

    def stats(self) -> dict[str, Any]:
        """Entries on disk, plus hits and misses since this Cache object was created."""
        with self._lock:
            entries, size = self._db.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(value)), 0) FROM entries").fetchone()
            by_name = dict(self._db.execute("SELECT name, COUNT(*) FROM entries GROUP BY name ORDER BY name").fetchall())
        return {"entries": entries, "characters": size, "hits": self.hits, "misses": self.misses, "by_name": by_name}

    def clear(self, name: str | None = None, older_than: float | None = None) -> int:
        """Delete entries: all of them, one function's, or those older than a number of seconds. Returns how many."""
        clauses, values = [], []
        if name is not None:
            clauses.append("name = ?")
            values.append(name)
        if older_than is not None:
            clauses.append("created < ?")
            values.append(self.clock() - older_than)
        with self._lock, self._db:
            return self._db.execute("DELETE FROM entries" + (" WHERE " + " AND ".join(clauses) if clauses else ""), values).rowcount

    def close(self) -> None:
        with self._lock:
            self._db.close()


USAGE = "usage: llmcache stats <file>\n       llmcache clear <file> [--name FUNCTION] [--older-than SECONDS]"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        command, path, rest = args[0], args[1], args[2:]
        options: dict[str, str] = {}
        while rest:
            flag = rest.pop(0)
            if flag not in ("--name", "--older-than") or command != "clear":
                raise ValueError
            options[flag] = rest.pop(0)
        older = float(options["--older-than"]) if "--older-than" in options else None
        if command not in ("stats", "clear"):
            raise ValueError
    except (IndexError, ValueError):
        print(USAGE, file=sys.stderr)
        return 2
    if not os.path.exists(os.path.expanduser(path)):
        print(f"llmcache: {path} does not exist", file=sys.stderr)
        return 1
    cache = Cache(path)
    try:
        if command == "stats":
            stats = cache.stats()
            print(f"{stats['entries']} entries, {stats['characters']} characters stored")
            for name, count in stats["by_name"].items():
                print(f"  {count:>6}  {name}")
        else:
            print(f"removed {cache.clear(options.get('--name'), older)} entries")
    finally:
        cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
