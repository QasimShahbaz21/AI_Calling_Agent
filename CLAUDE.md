# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A local Urdu loan-repayment voice assistant prototype. It talks through the laptop speakers and mic (no real phone dialing). Pipeline per caller turn: Whisper (STT) → LLM via Ollama (intent only) → plain-Python reply rules → Piper (TTS), wired together with Pipecat in `src/voice/`.

## Commands

Uses `uv` (Python >=3.12). Config comes from `.env` (see README for keys: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `WHISPER_*`, `PIPER_MODEL_PATH`, `AGENT_NAME`, etc.).

```powershell
uv sync
uv run python main.py                                   # run; loads data.json if present
uv run python main.py --customer-data data.json --spoken-name قاسم
uv run python -m scripts.check_voice_pipeline           # synthetic Urdu through VAD+Whisper+Piper (add --live-ollama)
uv run python -m scripts.check_call_accuracy            # whole scripted calls against the live LLM
uv run python -m scripts.check_call_accuracy --only fraud --model NAME --report models/voice-audit/dialogue.json
uv run python -m scripts.benchmark_stt refs.tsv --device cuda --details results.tsv
```

There are no unit tests (the `tests/` dir is empty; they were deliberately removed) and no linter config. `check_call_accuracy` needs a reachable Ollama server; it is the closest thing to a test suite. `--only <word>` is the way to run a single scenario. Its scenarios live in the `CALLS` dict as `(caller says, check)` steps, using the small check helpers above it (`says`, `reads_back`, `promised`, `ends_with`); the script returns a nonzero exit code on failures. It uses a fixed `CUSTOMER` (Qasim, 15000 borrowed / 12000 left), independent of `data.json`.

## Architecture

Two engines share the same public surface (`start`, `reply`, `check_in`, `warm_up`, `.state`), chosen by `CONVERSATION_MODE` in `factory.py`:

- `llm` (this branch's default): `llm_conversation.py` lets the LLM write every reply and decide when the call ends. It returns one JSON object (`llm_prompt.py` holds the schema, whose field order matters: the fields describing the reply come after `say`). The instructions are `prompts/call_agent.md`, one generic template filled per customer. The code only keeps state, turns digits into spoken Urdu words, writes `calls/results.jsonl`, and logs `Check this reply` for suspicious turns. It must not block or rewrite a reply, except one contradiction: a reply that asks a question and also sets `end_call` keeps the line open. Run `uv run python -m scripts.check_call_accuracy --mode llm` (or `--mode rules`) to compare.
- `rules`: everything below.

Rules-mode details:

The key design rule: **the LLM only classifies what the caller means; Python code makes every decision** (who the caller is, what was promised, when to hang up). Don't move decisions into the prompt.

- `src/conversation/conversation.py` — `Conversation.reply()` is the entry point; read `_decide` top to bottom. Order: ignore noise → until name confirmed, only handle identity (loan details are never spoken before confirmation) → if a payment was read back, a clear yes confirms it → otherwise `Interpreter` (LLM) yields an `Intent`, and `ReplyRules` picks the reply. State is deep-copied per turn so an interrupted turn changes nothing.
  - Shared `state.unclear_count` (capped by `MAX_UNCLEAR` in `reply_rules.py`) drives noise, unclear-name and unclear-turn handling: first noisy turn is silently ignored, then "say again", then a polite hang-up. Call results are recorded as `state.outcome` strings (`wrong_person`, `callback_requested`, `unclear`, …) and only logged — nothing is persisted.
  - If the LLM call throws, `_understand` falls back to `Intent.UNCLEAR` rather than failing the turn.
- `interpreter.py` + `prompt.py` — ask the LLM for an intent and *verify its output* against the caller's actual words using `src/understanding/` (amounts, days). `answer_guard.py` strips unsafe sentences from free-form LLM answers.
- `reply_rules.py` — one small method per `Intent`, registered in `self.rules`. `phrases.py` holds every fixed Urdu sentence. `models.py` has `Intent`, `CallState`, `CallInfo`, promise types.
- `src/understanding/` — LLM-free parsing of Urdu: `identity`, `days`, `amounts`, `short_replies` (yes/no/goodbye/noise).
- `src/voice/` — Pipecat pipeline, mic/echo-gate/silence handling. `src/services/ollama_client.py` — Ollama HTTP client. `src/customer.py` — loads `data.json` (`loan_left` is the repayment amount; no due date, so the agent asks for a day).
- `company.md` (repo root, path set by `COMPANY_FILE`) holds hand-written public facts about the lender. `factory.py` loads it into `CallInfo.company_facts` and `prompt.py` puts it in the LLM prompt as `COMPANY`. To let the assistant answer a new company question, add the fact there; anything not in `LOAN` or `COMPANY` must stay "not available, ask the lender". Keep facts sourced from the lender's own pages.
- Adding a new situation: add to `Intent` (`models.py`), describe with an example in `prompt.py`, add phrase in `phrases.py`, add a method in `reply_rules.py` and list it in `self.rules`, then add a scenario to `CALLS` in `scripts/check_call_accuracy.py` and run it.

## Gotchas

- Urdu text is the source of truth everywhere; console logs show a Roman-Urdu transliteration (`src/console.py`) for display only — never feed it back into the pipeline.
- Piper needs `models/urdu.onnx` plus its `.onnx.json`; `models/`, `.env` are gitignored.
- Echo gate mutes the mic during bot speech (+350 ms); set `AUDIO_ECHO_GATE=0` for headphones.
