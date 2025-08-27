# ragcode/session.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
from openai import OpenAI

@dataclass
class Turn:
    q: str
    a: str

@dataclass
class ChatSession:
    api_key: str
    chat_model: str
    max_turns: int = 8
    turns: List[Turn] = field(default_factory=list)
    summary: str = ""  # rolling summary for long chats

    def add_turn(self, q: str, a: str):
        self.turns.append(Turn(q, a))
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)

    def _make_summarizer_msgs(self) -> List[dict]:
        transcript = ""
        for t in self.turns:
            transcript += f"Q: {t.q}\nA: {t.a}\n\n"
        return [
            {"role":"system","content":"Summarize the conversation so far in <=150 words focusing on dev context and decisions."},
            {"role":"user","content":transcript.strip() or "No conversation yet."}
        ]

    def maybe_update_summary(self):
        """Summarize occasionally to keep context short."""
        if len(self.turns) < self.max_turns:  # wait until it fills up
            return
        client = OpenAI(api_key=self.api_key)
        msg = client.chat.completions.create(
            model=self.chat_model,
            messages=self._make_summarizer_msgs(),
            temperature=0.2,
        )
        self.summary = (msg.choices[0].message.content or "").strip()

    def build_history_msgs(self) -> List[dict]:
        msgs: List[dict] = []
        if self.summary:
            msgs.append({"role":"system", "content": f"Conversation summary:\n{self.summary}"})
        for t in self.turns[-self.max_turns:]:
            msgs.append({"role":"user", "content": t.q})
            msgs.append({"role":"assistant", "content": t.a})
        return msgs
