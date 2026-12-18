import asyncio
import unittest

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from dataclasses import asdict
from src.agents.conversation_graph import CallSession, ConversationGraph
from src.voice.graph_processor import GraphProcessor


class FakeReplyService:
    def __init__(self, end_call):
        self.end_call = end_call

    async def generate_reply(self, messages):
        return {
            "text": "جی، خدا حافظ۔" if self.end_call else "جی، آپ کا سوال کیا ہے؟",
            "end_call": self.end_call,
            "session": asdict(CallSession(stage="closing" if self.end_call else "identity")),
        }


class CaptureProcessor(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.text = []
        self.finished = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self.text.append(frame.text)
        if isinstance(frame, LLMFullResponseEndFrame):
            self.finished.set()
        await self.push_frame(frame, direction)


class GraphProcessorTests(unittest.IsolatedAsyncioTestCase):
    async def test_context_produces_response_frames(self):
        await self.check_response(False)

    async def test_wrong_number_closes_worker_after_reply(self):
        await self.check_response(True)

    async def check_response(self, end_call):
        capture = CaptureProcessor()
        conversation = ConversationGraph(FakeReplyService(end_call))
        conversation.session.identity_confirmed = True
        conversation.session.stage = "repayment"
        worker = PipelineWorker(Pipeline([GraphProcessor(conversation), capture]))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await worker.queue_frame(LLMContextFrame(LLMContext(messages=[
            {"role": "user", "content": "السلام علیکم"}
        ])))
        running = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(capture.finished.wait(), timeout=15)
            self.assertEqual(capture.text, ["جی، خدا حافظ۔" if end_call else "جی، آپ کا سوال کیا ہے؟"])
            if end_call:
                await asyncio.wait_for(asyncio.shield(running), timeout=5)
        finally:
            if not running.done():
                await worker.queue_frame(EndFrame())
                await asyncio.wait_for(running, timeout=15)
