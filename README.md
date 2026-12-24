# ADK Practice

Practice agents written while following Google's Agent Development Kit (ADK)
hands-on course. Each folder is a self-contained package demonstrating **a set of
related ADK patterns**, kept as a reference to come back to — not as a library.
Boilerplate is repeated on purpose so any single `agent.py` reads on its own.

Agents run on **OpenAI** by default, so `OPENAI_API_KEY` is all you need —
except for `research_agent`, which also needs `GOOGLE_API_KEY` for its Gemini sub-agents.

## Folder structure

| Folder | Pattern |
| --- | --- |
| [weather_bot/](weather_bot/) | Function tools (mock data), sub-agent delegation, session state, and model/tool guardrail callbacks. **Start here.** Script only. |
| [workflow_agent/](workflow_agent/) | `SequentialAgent`, `LoopAgent`, `ParallelAgent`, shared state via `output_key`, and two routing styles. |
| [research_agent/](research_agent/) | A controller delegating to Wikipedia / arXiv / web specialists, then writing a report to a file. |

Every folder has the same shape:

```text
<agent_name>/
├── __init__.py    # imports the agent module
└── agent.py       # agent definitions, plus a runnable demo in __main__
```

## Quick start

**1. Install** — this is a [uv](https://docs.astral.sh/uv/) project, pinned by `uv.lock`:

```powershell
uv sync
```

**2. Add your keys** — one `.env` in the repo root covers every agent:

```ini
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...      # only needed by research_agent
ANTHROPIC_API_KEY=...   # optional: only to try weather_bot on Claude
```

**3. Run it** — from the repo root, run any agent's canned demo as a script:

```powershell
uv run python -m weather_bot.agent
uv run python -m workflow_agent.agent
uv run python -m research_agent.agent
```

...or chat with `workflow_agent` or `research_agent` in the ADK dev UI:

```powershell
uv run adk web
```

`weather_bot` defines no `root_agent`, so it won't load in the dev UI. It runs the
stateful demo by default; change the call in its `__main__` block to try the
single-agent or team demo.

`workflow_agent` prints `DeprecationWarning`s about ADK's workflow agent classes
on startup — that's expected, not a problem.
