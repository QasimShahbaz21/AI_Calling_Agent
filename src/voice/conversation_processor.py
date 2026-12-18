"""Pass caller turns from Pipecat to the Conversation, and its replies back."""

import asyncio
import logging
import time

from pipecat.frames.frames import (
    CancelFrame,
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMarkerResponseFrame,
    LLMTextFrame,
    UserIdleTimeoutUpdateFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from src.conversation.conversation import Conversation
from src.conversation.models import CallReply
from src.conversation.phrases import SAY_AGAIN
from src.voice.speech_settings import SILENCE_ON_HOLD_SECONDS, SILENCE_SECONDS

logger = logging.getLogger(__name__)


class ConversationProcessor(FrameProcessor):
    def __init__(self, conversation: Conversation) -> None:
        super().__init__()
        self.conversation = conversation
        self._reply_task: asyncio.Task | None = None
        self._closing = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, (InterruptionFrame, CancelFrame)):
            await self._cancel_reply()
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._closing:
                return
            await self._cancel_reply()
            messages = [dict(message) for message in frame.context.get_messages()]
            self._reply_task = self.create_task(self._reply(messages))
        else:
            await self.push_frame(frame, direction)

    async def _reply(self, messages: list[dict]) -> None:
        started = time.monotonic()
        logger.info("Processing the caller's turn")
        try:
            reply = await self.conversation.reply(messages)
        except Exception:
            logger.exception("Conversation generation failed")
            reply = CallReply(SAY_AGAIN)
        logger.info("Reply ready after %.2fs", time.monotonic() - started)
        await self.broadcast_frame(
            UserIdleTimeoutUpdateFrame, timeout=SILENCE_ON_HOLD_SECONDS if reply.on_hold else SILENCE_SECONDS,
        )
        if not reply.text:
            # Nothing is spoken, so tell the user aggregator to restart its idle
            # timer; otherwise the silence check-in never comes.
            await self.broadcast_frame(LLMMarkerResponseFrame, raw="", kind="silent")
            return
        await self.push_frame(LLMFullResponseStartFrame())
        await self.push_frame(LLMTextFrame(reply.text))
        await self.push_frame(LLMFullResponseEndFrame())
        if reply.end_call:
            self._closing = True
            await self.push_frame(EndWorkerFrame(reason="Caller turn closed the conversation"))

    async def _cancel_reply(self) -> None:
        if self._reply_task is not None:
            await self.cancel_task(self._reply_task)
            self._reply_task = None

    async def cleanup(self) -> None:
        await self._cancel_reply()
        await super().cleanup()
