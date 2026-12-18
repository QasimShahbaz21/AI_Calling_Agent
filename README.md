# Urdu voice assistant

This local prototype starts an Urdu conversation through the laptop speakers
and listens through its microphone. It does not dial phone numbers.

## Structure

| File | Responsibility |
|---|---|
| `main.py` | Creates and connects the application services |
| `src/config.py` | Reads environment settings |
| `src/services/ollama_service.py` | Requests generated Urdu replies and validates response structure |
| `src/agents/conversation_graph.py` | Holds the system prompt, customer context and per-call memory |
| `src/voice/graph_processor.py` | Connects Pipecat frames to LangGraph |
| `src/voice/voice_agent.py` | Builds the microphone, STT and TTS pipeline |

Pipecat handles audio and turn-taking. Ollama generates each
spoken Urdu reply using the customer record and conversation. The system prompt
in `src/agents/conversation_graph.py` instructs it to answer loan questions,
discuss proposals and redirect unrelated topics politely. The opening is fixed:
it greets the caller and asks whether they are the customer. After a yes, the
agent states the amount borrowed and the amount left, then asks for a payment
date. `src/agents/identity.py` interprets the answer in code, so the model cannot
reopen the name check, and no loan detail is spoken before the caller confirms.
Piper speaks the generated text.

Each model response also returns structured call memory, including identity,
the proposed amount and date, confirmation, and outcome. This memory is held
per call in RAM. Progress is independent of exact assistant wording. The API
response structure is validated before its text reaches Piper. The prompt
governs the factual content and conversational decisions.

The service checks the installed model's chat template. For a Qwen3.5 import
whose template contains only `{{ .Prompt }}`, it supplies Qwen role framing
through Ollama's raw generation API. This ensures the system instructions and
conversation history reach that imported model.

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

The prompt covers wrong persons, relatives, partial payments, financial
hardship, disputes, prior-payment claims, human assistance, and callback
requests. It requires an offered date and amount to be read back for
confirmation, and treats conditional offers as unconfirmed. Missing fees,
payment instructions and due dates must be described as unavailable.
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
The system prompt instructs the model to ask focused clarifications and close
politely after two consecutive clarification questions.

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
`--live-ollama` to run this check with the configured model. The call accuracy
check sends varied fabricated text cases to the same server and checks facts
and call memory. Review the generated wording alongside those checks.
These are scenario checks, not a production accuracy score. In live testing the
configured 9B model sometimes repeated the greeting or suggested an unsolicited
payment day despite the prompt. Schema validation catches malformed control
data and inconsistent promise/closing flags; it cannot guarantee the truth or
quality of every generated sentence. Review recorded calls before deployment.

Save the generated replies and per-call memory for review with:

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

Conversation history is held in memory by Pipecat. The JSON record supplies
the name and loan figures. The prototype has no transaction ledger, callback
scheduler, CRM persistence, or handoff integration. The prompt requires the
model to describe these limits honestly. Keep
`.env`, recordings, and model files out of Git.
