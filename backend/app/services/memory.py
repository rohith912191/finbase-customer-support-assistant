"""In-memory, per-conversation chat history (bounded)."""
from __future__ import annotations

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass
class Turn:
    question: str
    standalone_question: str
    answer: str


class ConversationMemory:
    def __init__(self, max_turns: int = 6, max_conversations: int = 1000):
        self.max_turns = max_turns
        self.max_conversations = max_conversations
        self._data: OrderedDict[str, deque[Turn]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, conversation_id: str) -> list[Turn]:
        with self._lock:
            turns = self._data.get(conversation_id)
            return list(turns) if turns else []

    def add(self, conversation_id: str, turn: Turn) -> None:
        with self._lock:
            if conversation_id not in self._data:
                self._data[conversation_id] = deque(maxlen=self.max_turns)
            self._data[conversation_id].append(turn)
            self._data.move_to_end(conversation_id)
            while len(self._data) > self.max_conversations:
                self._data.popitem(last=False)

    def clear(self, conversation_id: str) -> bool:
        with self._lock:
            return self._data.pop(conversation_id, None) is not None
