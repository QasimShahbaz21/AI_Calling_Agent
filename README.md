# Urdu voice assistant

This local prototype starts an Urdu conversation through the laptop speakers
and listens through its microphone. It does not dial phone numbers.

## How a call works

1. The assistant greets the caller and asks whether they are the customer.
   Nothing about the loan is said until the caller confirms.
2. It states the amount borrowed and the amount left, and asks for a payment day.
3. For every caller turn:
   - **Whisper** turns the speech into text.
   - The **LLM** answers one question: *what does the caller mean?* It picks an
     intent, such as `offer_payment` or `cannot_pay`, and answers general questions.
   - **Plain Python code** checks the amount and day against the caller's own words,
     then chooses the reply.
   - **Piper** speaks the reply.
4. A payment is saved as a promise only after the code reads back the amount and
   day and the caller says yes.

The LLM never decides who the caller is, what was promised or when to hang up.

## Two ways to run a call

`CONVERSATION_MODE` in `.env` chooses who runs the call.

| Mode | Who decides | Use it for |
|---|---|---|
| `llm` (default on this branch) | The LLM understands the caller, writes every reply and decides when to end the call. | The most natural calls. |
| `rules` | The LLM only labels what the caller means. Code chooses every reply. | The strictest control, the same answers every time. |

In `llm` mode the instructions live in `prompts/call_agent.md`. It is one template for every
customer. The code fills in the agent, the lender, the customer's name and loan, today's date and
the lender facts from `company.md`. To change how the agent behaves, edit that file. Nothing about
one customer is written in it. The code around the LLM only keeps the call state, speaks digits as
Urdu words, saves the result of each call to `calls/results.jsonl` and logs anything that looks
wrong (`Check this reply`). It never blocks a reply.

Several customers go in one file (see `customers.sample.json`). Choose one to call with
`uv run python main.py --customer-data customers.sample.json --customer-id 2`.

## Where to find things

| File | What it does |
|---|---|
| `main.py` | Starts the program |
| `src/config.py` | Reads the settings in `.env` |
| `src/customer.py` | Reads the customer from `data.json` |
| **`src/conversation/`** | **Decides what to say** |
| `conversation.py` | Runs one call, step by step. Start reading here |
| `models.py` | The data types: intents, call facts, promise and call memory |
| `prompt.py` | The instructions for the LLM |
| `interpreter.py` | Asks the LLM what the caller means and checks its work |
| `reply_rules.py` | One small method for each intent |
| `phrases.py` | Every fixed Urdu sentence |
| `answer_guard.py` | Removes unsafe sentences from LLM answers |
| `factory.py` | Builds a conversation from the settings and customer |
| **`src/understanding/`** | **Reads the caller's words without the LLM** |
| `identity.py` | Is this the customer? |
| `days.py`, `amounts.py` | Payment days and rupee amounts |
| `short_replies.py` | Yes, no, goodbye and similar |
| `src/services/ollama_client.py` | Talks to the Ollama server |
| `src/voice/` | Microphone, Whisper, Piper and the silence timer |

## Common changes

| To change | Edit |
|---|---|
| What the assistant says | `src/conversation/phrases.py` |
| What happens in a situation | The matching method in `src/conversation/reply_rules.py` |
| A day name or spelling that was missed | `src/understanding/days.py` |
| How long silence may last | `src/voice/speech_settings.py` |

To add a new situation, for example "the caller moved to another city":

1. Add it to `Intent` in `models.py`.
2. Describe it with an example in `prompt.py`.
3. Add its sentence to `phrases.py`.
4. Write one method in `reply_rules.py` and list it in `self.rules`.
5. Add a test call to `CALLS` in `scripts/check_call_accuracy.py` and run it.

## Run

Set these values in `.env` using your server address and local voice path.

```env
OLLAMA_BASE_URL=http://your-server:11434
OLLAMA_MODEL=qwen3.5:9b
WHISPER_MODEL=small
WHISPER_DEVICE=auto
PIPER_MODEL_PATH=models/urdu.onnx
```

For a loan repayment call, supply the customer, agent, lender and actual repayment
details in the same environment file. The example names are Faiza from Hakeem
calling Hamza. Dates and amounts written in Urdu words are suitable for the
voice, for example `بیس دسمبر` and `پانچ ہزار`.

```env
AGENT_NAME=فائزہ
LENDER_NAME=حکیم
CUSTOMER_NAME=حمزہ
REPAYMENT_DATE=
REPAYMENT_AMOUNT=
```

Empty repayment settings omit a specific amount and date. Supplied details
need to match the intended customer's account.

Keep the matching `urdu.onnx.json` beside the Piper model. Whisper downloads
its model on first use. `WHISPER_DEVICE=auto` tests a CUDA decode before
opening the microphone and falls back to CPU if CUDA is unavailable.
`WHISPER_DEVICE=cpu` or `cuda` selects a device explicitly.

The default speaker echo gate stops mic input during bot speech and for
350 ms afterward. With headphones, set `AUDIO_ECHO_GATE=0` to allow
interruptions and preserve speech that starts immediately after a reply.

RNNoise suppression is off by default. In the saved Urdu–English replay tests,
its processing removed useful speech detail, including with added fan noise.
`AUDIO_NOISE_SUPPRESSION=1` enables it for comparison on a different microphone.
Near-silent segments bypass Whisper to prevent invented text from silence.
After two unclear replies in a row, the next one ends the call politely. A
silent caller hears two check-ins and then a goodbye.

Every caller turn logs `Whisper confidence`, the average log-probability of the
words it wrote. A value near 0 is sure, and lower is less sure. Read a few
real calls to see what a garbled turn scores, then set `STT_MIN_LOGPROB` in
`.env` (for example `STT_MIN_LOGPROB=-0.9`). A turn that scores below it is
dropped, and the assistant asks the caller to say it again instead of acting on
a guess. It is off until you set it. A value that is too high makes the
assistant ask for repeats too often.

```powershell
uv sync
uv run python main.py
```

When `data.json` is present, the local session loads its customer name,
`loan_borrowed` and `loan_left`. The remaining balance is the repayment
amount. The record has no due date, so the agent asks when the customer can
repay. To select a record and supply an Urdu pronunciation for its name, run

```powershell
uv run python main.py --customer-data data.json --spoken-name قاسم
```

The optional `spoken_name` field in the customer JSON stores an Urdu spelling
for Piper, for example `"spoken_name": "قاسم"`. The `--spoken-name` argument
overrides it for one session. The record's `name` remains the account name.

For the supplied Qasim example, the agent asks whether it is speaking with
Qasim. After a yes, it says that 15,000 rupees were borrowed and 12,000 rupees
remain, then asks for a payment date. This session uses the local microphone and speakers.
Set `AUDIO_OUTPUT_DEVICE` to a PyAudio output index to select the session's
speaker device when Windows routes audio to headphones.

## Check quality

Speech diagnostic messages in the console display Roman Urdu, for example
`Finished TTS [Mazrat, aap ki baat wazeh nahi hui.]`. This is a display
transliteration. The recognizer, conversation history and Urdu voice retain
their original text. Call vocabulary has explicit spellings, while unfamiliar
words use an approximate letter transliteration.

```powershell
uv run python -m scripts.check_voice_pipeline
uv run python -m scripts.check_call_accuracy
```

The voice check feeds synthetic Urdu through VAD and Whisper, checks that
the transcript preserves negation, and waits for Piper reply audio. Add
`--live-ollama` to run this check with the configured model.

The call accuracy check plays whole made-up calls against the live model and
checks each step. `--only fraud` plays only the calls with that word in their
name, and `--model NAME` tries another installed model. These are scenario
checks, not a production accuracy score. Real callers will say things that no
check covers, so review recorded calls before deployment.

Save every reply for review with:

```powershell
uv run python -m scripts.check_call_accuracy --report models/voice-audit/dialogue.json
```

The report directory is created automatically. The synthetic voice check does not
open the microphone or play audio through the headphones.

Use a UTF-8 TSV with a WAV path and reference transcript per line to measure
Whisper on your own labeled clips. WAV paths are relative to the manifest.

```powershell
uv run python -m scripts.benchmark_stt path/to/references.tsv --device cuda --details results.tsv
```

This reports normalized word and character error rates plus warm decode
latency. It measures the recognizer directly. The voice check covers the
local pipeline's turn detection.

Conversation history is held in memory for one call. The result of a call is
written only to the console log. The prototype has no transaction ledger, callback
scheduler, CRM storage, or handoff to a person, and the assistant says so when
asked. Keep `.env`, recordings, and model files out of Git.
