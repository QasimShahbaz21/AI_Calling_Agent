"""Check on a silent caller, and end the call when nobody answers."""

import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)
# Check-ins played for silence or unrecognized speech before the call ends.
MAX_CHECK_INS = 2


class SilenceWatcher:
    def __init__(
        self, say: Callable[[str], Awaitable[None]], say_goodbye: Callable[[], Awaitable[None]],
    ) -> None:
        self._say = say
        self._say_goodbye = say_goodbye
        self._check_ins = 0
        self._ended = False

    def caller_spoke(self) -> None:
        self._check_ins = 0

    async def nothing_heard(self, message: str) -> None:
        """Play the message, or end the call after too many tries in a row."""
        if self._ended:
            return
        self._check_ins += 1
        if self._check_ins <= MAX_CHECK_INS:
            logger.info("No caller reply recognized. Playing check-in %d.", self._check_ins)
            await self._say(message)
            return
        self._ended = True
        logger.info("Caller still silent after %d check-ins. Ending the call.", MAX_CHECK_INS)
        await self._say_goodbye()
