"""Coordinate guidance with committing a streamed workspace turn."""
from contextlib import contextmanager
from threading import RLock
import asyncio

from fastapi import HTTPException

class TurnNotes(dict):
    sealed = False
    stopped = False
    reading = None

    async def packets(self, source):
        try:
            while not self.stopped:
                self.reading = asyncio.create_task(source.__anext__())
                try:
                    packet = await self.reading
                except StopAsyncIteration:
                    return
                except asyncio.CancelledError:
                    if self.stopped:
                        return
                    raise
                finally:
                    self.reading = None
                if not self.stopped:
                    yield packet
        finally:
            await source.aclose()

class LiveTurns:
    def __init__(self):
        self.lock = RLock()
        self.active = {}

    @contextmanager
    def open(self, owner, turn_id, *, stream=False):
        with self.lock:
            if owner in self.active:
                raise HTTPException(409, "Another reply is active in this chat.")
            notes = TurnNotes()
            notes.stream = stream
            self.active[owner] = (turn_id, notes)
        try:
            yield notes
        finally:
            with self.lock:
                if self.active.get(owner, (None, None))[1] is notes:
                    del self.active[owner]

    def steer(self, owner, turn_id, note_id, text):
        with self.lock:
            target, notes = self.active.get(owner, (None, None))
            if target != turn_id or notes.sealed or notes.stopped:
                raise HTTPException(409, "This reply has ended. Queue the message to send it next.")
            if note_id in notes:
                if notes[note_id] != text:
                    raise HTTPException(409, "This message ID was already used.")
            else:
                if len(notes) >= 32 or sum(map(len, notes.values())) + len(text) > 300000:
                    raise HTTPException(422, "Too many instructions for one reply.")
                notes[note_id] = text
            return {"accepted": True}

    def stop_stream(self, owner, turn_id):
        with self.lock:
            target, notes = self.active.get(owner, (None, None))
            if target != turn_id or not notes.stream or notes.sealed:
                return False
            notes.stopped = True
            if notes.reading:
                notes.reading.get_loop().call_soon_threadsafe(notes.reading.cancel)
            return True


def guided_text(text, notes):
    return "\n\n".join([text, *notes])
