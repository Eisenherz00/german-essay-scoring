# Agent instructions

Rules for every AI coding agent in this Python repository. Where the project's own config
(`pyproject.toml`, ruff, mypy, pytest settings) differs, the project's config wins.

Contents: Before you start · Commands · Boundaries · Modern Python · Comments and docstrings ·
Design · Code smells · Errors, I/O and logging · Data · Tests · Reviewing · Writing docs.

## Before you start

- Read `README.md` and `pyproject.toml` (or `requirements*.txt`) to learn what the project
  does, its minimum Python version, its package manager and its tools.
- Take the request as the spec: the ticket's acceptance criteria when the task names one,
  otherwise the developer's message. Ask before coding only when what counts as done is unclear.
- Read the neighbouring modules first and follow their conventions; add a new one only when
  you can name the pain it removes.
- Public contract: anything code outside this repository may depend on (public APIs, CLI
  flags, file formats, schemas, job ids, published names). Treat it as fixed unless the task
  says to change it.

## Commands

- Use the project's runner: `uv run …` with `uv.lock`, `poetry run …` with `poetry.lock`,
  otherwise the active virtualenv.
- Validate every change with `make check` (or the equivalent in `Makefile`, `noxfile.py`,
  `tox.ini`); without one, run what the project configures, usually `ruff check .`,
  `ruff format --check .`, `mypy` and `pytest`.
- Faster loop: run only the test files you touched.
- Run modules from the repository root with `python -m <package>.<module>`.

## Boundaries

Always:
- Run the validation before saying a change is done; report what ran and what failed.
- Keep the diff to the task: leave untouched code unformatted, unrenamed and unmoved.
- Fix the cause of a `FutureWarning` or `DeprecationWarning` raised by this repository's code.
  Filter one raised inside a third-party package only in the pytest config, with a ticket.
- Change every environment's config alike when a change applies to all.
- End every commit message you propose with your `Co-authored-by:` trailer.
- Stop and report after two or three failed attempts at the same problem: what you tried,
  what failed, what you suspect.

Ask first:
- Before running a command that reaches the network, writes to storage outside the
  repository, costs money or runs for more than a few minutes: `docker`, cloud CLIs,
  database migrations, API calls. Anything on staging or production.
- Before deleting a test or code you believe is dead; show the proof first.
- Before adding, removing or upgrading a dependency, or changing the public contract.
- Before a refactor larger than the task: propose it.

Never:
- Use production credentials; print or commit credentials, tokens or keys.
- Commit, push or switch branches unless the developer asks.
- Reference private planning notes, local note folders or experiment ids in code or docs.
- Edit a test or its expected value to make it pass. When a test fails, decide whether the
  code or the test is wrong and say which before changing either.

## Modern Python

Use only syntax the project's minimum Python version supports (`requires-python` in
`pyproject.toml`). Each rule names its minimum version; below it, use the fallback given.

- 3.10: builtin generics and `X | None`. No `from __future__ import annotations`. Annotate
  every function, including `-> None`.
- 3.11: `Self` for methods that return their own class; `StrEnum` for string enums, not
  `class X(str, Enum)` or bare string constants. Below 3.11, use `typing_extensions.Self`
  if the project already depends on it, else `class X(str, Enum)`.
- 3.12: PEP 695, `def first[T](...)` and `type JsonValue = ...`; no `TypeVar`, no
  `TypeAlias`. Below 3.12, use `TypeVar` and `TypeAlias`.
- 3.10: `@dataclass(frozen=True, kw_only=True)` for value records.
- 3.10: `match` to dispatch on an enum or a shape; `if`/`elif` for presence checks and ranges.
- `pathlib.Path` for local paths; plain `str` for values that may be URIs.
- 3.11: `datetime.now(UTC)` (below 3.11: `timezone.utc`) and `zoneinfo.ZoneInfo`; never
  `utcnow()` or naive datetimes.
- Silence a checker only with a code and a reason: `# type: ignore[arg-type]  # stubs lag`,
  `# noqa: E501`. Prefer a precise type to `Any` or `cast`.

## Comments and docstrings

- Google style, descriptive mood ("Loads…"). Function: a summary line, then `Args:`,
  `Returns:`, `Raises:`. Class: a summary line, then what it holds.
- The first line names the thing, as a positive statement. Never open with "Not…", "No…",
  "Unlike…" or a justification. What before why.
- One owner per fact: write it once where it is defined; elsewhere refer to it
  ("see `MAX_RETRIES`").
- Inline comments are one line. A `TODO` names a ticket: `# TODO: ABC-123 - Drop after X.`
- A comment that explains unclear code: rename or extract first.

## Design

- Start with the simplest thing: a function, then a frozen dataclass, then a `Protocol`.
  Add a pattern only when you can name the pain it removes.
- A refactor must remove concepts; if it adds classes and nothing gets easier, undo it.
- Strategy as a `dict[str, Callable]` chosen by a config value, not a class per variant.
- Factory: one function maps an enum member to a class with `match`.
- Named constructors (`from_config`, `from_env`) for environment lookup, never in `__init__`.
- Dependency injection: pass clients, storage, clocks and dates in; tests pass fakes.
- Thin entry point: `main()` composes load, process, write, and holds no logic itself.
- Avoid: Singleton (use `functools.cache`), Builder, registry classes, Visitor, State,
  template-method hooks, `@staticmethod` (write a module-level function), hand-rolled caches
  (use `functools.cached_property`).

```python
# Avoid: a class per variant, chosen by an if-chain elsewhere.
class CsvExporter(Exporter): ...
class JsonExporter(Exporter): ...

# Prefer: one dict, looked up by the config value.
EXPORTERS: dict[str, Callable[[list[Row]], str]] = {"csv": to_csv, "json": to_json}
output = EXPORTERS[config.export_format](rows)
```

## Code smells

- Long parameter list (more than about four, same-typed neighbours, boolean flags): group
  values that travel together in a frozen dataclass; make options keyword-only after `*`;
  split a function a boolean flag switches into two.
- Long function (several jobs, section comments, three levels of nesting): extract each
  section into a function named after it.
- Large class that changes for unrelated reasons: split it by reason to change.
- Raw strings for names with meaning: use a `StrEnum` or a named constant.
- Reaching into internals (`order.customer.address.city`): give the owner a method.
- Speculative generality ("for later" parameters or hooks): leave them out.
- Import-time side effects: no `sys.path.insert`, `os.environ[...] =`, `logging.basicConfig`
  or network calls at module scope.
- `assert` for validation vanishes under `python -O`: raise `ValueError`.
- Mutable default arguments; bare `except:` or `except Exception: pass`.
- pandas: no `inplace=True`, no chained assignment; use `assign` or `.loc`.
- Dead code: prove it is unused (imports, call sites, entry points, tests), then ask before
  deleting.

```python
# Avoid: nobody can read what 3, 0.5, 30 and True mean at the call site.
client = make_client(url, 3, 0.5, 30, True)

# Prefer: grouped values and keyword-only options.
client = make_client(url, config.retry, verify_tls=True)
```

## Errors, I/O and logging

- Raise the most specific exception that fits, or a project exception; catch only what you
  can handle. Wrap with `raise NewError(...) from err` to keep the cause.
- Library code logs with `logger = logging.getLogger(__name__)`; `print` only in CLI output.
  Configure logging once, in `main()`.
- Pass `encoding="utf-8"` to every `open()`, `read_text()` and `write_text()`.
- `subprocess.run([...], check=True)` with an argument list; never `shell=True`.
- Never `pickle.load`, `eval` or `yaml.load` (use `yaml.safe_load`) on data from outside the
  repository.

## Data

- Treat raw input data as read-only; write derived data to a separate folder.
- Never commit generated or large data files; commit the code that produces them.
- Check every `merge` / `join`: pass `validate=` (`"one_to_one"`, `"many_to_one"`) and
  compare row counts before and after.
- Set `dtype=` when reading CSV or Parquet columns whose type matters (ids, codes, dates).
- Pass a `seed` or `numpy.random.Generator` into every random step; never rely on global
  random state.
- Fail loudly on unexpected values (unknown category, missing key, empty frame) instead of
  dropping or filling them silently.

## Tests

- pytest. Unit tests have no network, cloud, database or sleep; keep integration tests apart.
- Name tests in prose: subject, scenario, expected result
  (`test_upsert_replaces_rather_than_appends`). "and" in a name usually means two tests.
- Arrange, Act, Assert, with the Act on its own line. One call under test.
- The smallest input that proves the behaviour; name values that matter
  (`AN_EXPIRED_USER_ID = 4821`).
- No `if`, `for` or `while` in a test: use `@pytest.mark.parametrize` with `ids=`.
- No shared mutable state, no new `autouse=True` fixtures. Pass dates and clocks in, or
  `monkeypatch` the clock.
- Assert behaviour through the public entry point and on state (the returned or written
  value), not on calls. Doubles, best first: real object, fake, stub, mock.
- ML code: assert shapes, invariants, determinism under a fixed seed; never a score threshold.
- Cover what would silently give a wrong result: guards, empty inputs, failure paths.
- Flag change-detector tests and propose a replacement: if a constant and its assert can
  change in one commit with nothing else breaking, test the behaviour the constant drives.

```python
# Avoid: the Act hides in the assert; a loop hides which case failed.
def test_to_minutes() -> None:
    for unit, expected in [("h", 60), ("d", 1440)]:
        assert to_minutes(1, unit) == expected


# Prefer
@pytest.mark.parametrize(
    ("unit", "expected"), [("h", 60), ("d", 1440)], ids=["hour", "day"]
)
def test_to_minutes_converts_one_unit(unit: str, expected: int) -> None:
    """Converts one hour or one day to minutes."""
    minutes = to_minutes(1, unit)

    assert minutes == expected
```

## Reviewing

After a code change, or when asked to review, check the diff (`git diff`, `git diff --staged`
and untracked files) against this file. Report only; do not edit while reviewing. Flag:

- wrong logic, unhandled cases, behaviour the task did not ask for;
- logic changes without a test that covers them;
- changes to the public contract;
- credentials, tokens, keys or account ids in code, config or logs;
- a config change made for one environment when it should apply to all;
- dependency changes that ignore the comments next to the pins.

One finding per problem, at most three short lines: `file:line`, what goes wrong and when,
then `Fix:` and the change in one sentence. Order by severity: bugs, missing tests, rules,
style. End with a one-line verdict: ready, ready after fixes, or needs rework.

## Writing docs

- One rule per bullet, imperative and checkable: "Run `make check`", not "test your code".
- Name the concrete thing: path, command, symbol, version.
- State the current rule only: no dates, "new", "recently" or change history.
- No contradictions: search for the old wording before you change a rule.
