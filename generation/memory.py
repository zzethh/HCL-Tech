"""Persistent memory in PostgreSQL (SQLite works for local tests through the same SQLAlchemy models).

Tables (prefixed so they never clash with the team's user tables; user_id is text, no foreign key yet):
  memory_conversations  one row per chat session (user, repository, title, rolling summary)
  memory_messages       every turn: question, answer, the router's rewritten query, citations, key identifiers
  memory_facts          long-term notes or decisions tied to a repository ("we treat PLUGIN_TESTING_SETUP as the gate")

How it is used (window + summary + facts, chosen in Stage 0):
  * the last CODESENSE_MEMORY_WINDOW turns go to the router (CONTEXTUAL rewrite) and to the generator
  * older turns are folded into a rolling summary so the prompt stays bounded
  * identifiers from earlier answers become extra lookup terms for evidence expansion (follow-ups like
    "where is that constant defined?" need them)
  * facts relevant to the question are shown to the generator as lower-trust context; a fact that disagrees
    with current code is reported as a memory_vs_code conflict and can be marked stale
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

IDENT = re.compile(r"\b([A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z]+(?:_[a-z0-9]+)+|[\w/]+\.py)\b")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Conversation(Base):
    __tablename__ = "memory_conversations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    title: Mapped[str] = mapped_column(String(300), default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)


class Message(Base):
    __tablename__ = "memory_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("memory_conversations.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    rewritten_query: Mapped[str] = mapped_column(Text, default="")
    citations: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    terms: Mapped[List[str]] = mapped_column(JSON, default=list)
    trace_id: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Fact(Base):
    __tablename__ = "memory_facts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    repo_id: Mapped[str] = mapped_column(String(128), index=True)
    text: Mapped[str] = mapped_column(Text)
    citations: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(16), default="active")  # active | stale
    repo_commit: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


def identifiers(text: str, limit: int = 8) -> List[str]:
    seen: List[str] = []
    for m in IDENT.finditer(text or ""):
        if m.group(1) not in seen and len(m.group(1)) > 4:
            seen.append(m.group(1))
    return seen[:limit]


class MemoryStore:
    def __init__(self, url: str, window: int = 4) -> None:
        self.engine = create_engine(url, pool_pre_ping=True, future=True)
        Base.metadata.create_all(self.engine)
        self.window = window

    def start(self, user_id: str, repo_id: str, title: str = "") -> str:
        with Session(self.engine) as s:
            conv = Conversation(user_id=user_id, repo_id=repo_id, title=title[:300])
            s.add(conv)
            s.commit()
            return conv.id

    def history(self, conversation_id: str) -> Dict[str, Any]:
        """{'turns': last N turns, 'summary': rolling summary of older turns, 'terms': identifiers from recent answers}."""
        with Session(self.engine) as s:
            conv = s.get(Conversation, conversation_id)
            rows = s.scalars(select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id.desc()).limit(self.window)).all()
        turns = [{"user": m.question, "assistant": m.answer, "citations": m.citations, "rewritten_query": m.rewritten_query} for m in reversed(rows)]
        terms = list(dict.fromkeys(t for m in rows for t in (m.terms or [])))[:10]
        return {"turns": turns, "summary": conv.summary if conv else "", "terms": terms}

    def add_turn(self, conversation_id: str, question: str, answer: str, citations: List[dict], rewritten_query: str = "",
                 trace_id: str = "") -> None:
        terms = identifiers(answer + " " + " ".join(c.get("path") or "" for c in citations))
        with Session(self.engine) as s:
            s.add(Message(conversation_id=conversation_id, question=question, answer=answer, rewritten_query=rewritten_query or "",
                          citations=[{"file_path": c.get("path"), "start_line": c.get("start_line"), "end_line": c.get("end_line")} for c in citations if c.get("valid", True)],
                          terms=terms, trace_id=trace_id or ""))
            conv = s.get(Conversation, conversation_id)
            count = len(s.scalars(select(Message.id).where(Message.conversation_id == conversation_id)).all())
            if conv is not None and count > self.window:  # fold the turn that just left the window into the summary
                old = s.scalars(select(Message).where(Message.conversation_id == conversation_id).order_by(Message.id)
                                .offset(count - self.window - 1).limit(1)).first()
                if old is not None:
                    line = f"Q: {old.question[:150]} -> A: {old.answer.split('. ')[0][:200]}"
                    conv.summary = "\n".join((conv.summary.split("\n") + [line])[-10:]).strip()
            s.commit()

    def remember(self, user_id: str, repo_id: str, text: str, citations: Optional[List[dict]] = None, repo_commit: str = "") -> int:
        with Session(self.engine) as s:
            fact = Fact(user_id=user_id, repo_id=repo_id, text=text, citations=citations or [], repo_commit=repo_commit)
            s.add(fact)
            s.commit()
            return fact.id

    def facts(self, user_id: str, repo_id: str, question: str, k: int = 3) -> List[str]:
        """Active facts sharing identifiers or words with the question (simple, explainable overlap ranking)."""
        words = {w.lower() for w in re.findall(r"[A-Za-z_][\w]{3,}", question)}
        with Session(self.engine) as s:
            rows = s.scalars(select(Fact).where(Fact.user_id == user_id, Fact.repo_id == repo_id, Fact.status == "active")).all()
        scored = sorted(((len(words & {w.lower() for w in re.findall(r'[A-Za-z_][\w]{3,}', f.text)}), f.text) for f in rows), reverse=True)
        return [t for n, t in scored[:k] if n > 0]

    def mark_stale(self, fact_id: int) -> None:
        with Session(self.engine) as s:
            fact = s.get(Fact, fact_id)
            if fact:
                fact.status = "stale"
                s.commit()
