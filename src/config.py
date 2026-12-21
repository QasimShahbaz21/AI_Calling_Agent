"""Environment configuration for the voice assistant."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    ollama_model: str
    whisper_model: str
    piper_model_path: Path
    audio_input_device: int | None = None
    audio_output_device: int | None = None
    audio_noise_suppression: bool = False
    whisper_device: str = "auto"
    audio_echo_gate: bool = True
    lender_name: str = "حکیم"
    agent_name: str = "فائزہ"
    customer_name: str = "حمزہ"
    repayment_date: str = ""
    repayment_amount: str = ""
    company_file: Path = Path("company.md")
    stt_min_logprob: float | None = None
    conversation_mode: str = "llm"
    prompt_file: Path = Path("prompts/call_agent.md")
    call_log_file: Path | None = Path("calls/results.jsonl")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        audio_input_device = os.getenv("AUDIO_INPUT_DEVICE")
        audio_output_device = os.getenv("AUDIO_OUTPUT_DEVICE")
        whisper_device = os.getenv("WHISPER_DEVICE", "auto").strip().lower()
        conversation_mode = os.getenv("CONVERSATION_MODE", "llm").strip().lower()
        if conversation_mode not in {"llm", "rules"}:
            raise ValueError("CONVERSATION_MODE must be llm or rules")
        call_log = os.getenv("CALL_LOG_FILE", "calls/results.jsonl").strip()
        if whisper_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("WHISPER_DEVICE must be auto, cpu, or cuda")
        return cls(
            ollama_url=url.removesuffix("/v1"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
            whisper_model=os.getenv("WHISPER_MODEL", "small"),
            piper_model_path=Path(os.getenv("PIPER_MODEL_PATH", "models/urdu.onnx")).resolve(),
            audio_input_device=int(audio_input_device) if audio_input_device else None,
            audio_output_device=int(audio_output_device) if audio_output_device else None,
            audio_noise_suppression=os.getenv("AUDIO_NOISE_SUPPRESSION", "0") != "0",
            whisper_device=whisper_device,
            audio_echo_gate=os.getenv("AUDIO_ECHO_GATE", "1") != "0",
            lender_name=os.getenv("LENDER_NAME", "حکیم").strip(),
            agent_name=os.getenv("AGENT_NAME", "فائزہ").strip(),
            customer_name=os.getenv("CUSTOMER_NAME", "حمزہ").strip(),
            repayment_date=os.getenv("REPAYMENT_DATE", "").strip(),
            repayment_amount=os.getenv("REPAYMENT_AMOUNT", "").strip(),
            company_file=Path(os.getenv("COMPANY_FILE", "company.md")),
            conversation_mode=conversation_mode,
            prompt_file=Path(os.getenv("PROMPT_FILE", "prompts/call_agent.md")),
            call_log_file=Path(call_log) if call_log else None,
            stt_min_logprob=float(os.getenv("STT_MIN_LOGPROB")) if os.getenv("STT_MIN_LOGPROB") else None,
        )
