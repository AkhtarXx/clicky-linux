"""
MemPalace Memory Microservice for Clicky.

A standalone service layer that wraps MemPalace for persistent, searchable
long-term memory. Designed as a microservice boundary — Clicky's voice pipeline
calls into this module and never touches MemPalace internals directly.

The service is fully optional: if mempalace is not installed or the palace is
not initialized, all operations degrade gracefully (return empty results, skip
storage) so the rest of Clicky works unchanged.

Architecture:
    ClickyDesktopController
        └── MemoryService  (this module)
                ├── retrieve_context(query) → List[MemoryResult]
                ├── store_exchange(user_text, assistant_text)
                ├── store_knowledge(subject, predicate, object_)
                ├── query_knowledge(entity) → List[KnowledgeFact]
                └── get_status() → MemoryStatus
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("clicky.memory")


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class MemoryResult:
    """A single memory retrieval result."""
    content: str
    wing: str
    room: str
    similarity: float
    drawer_id: str


@dataclass
class KnowledgeFact:
    """A single knowledge graph fact."""
    subject: str
    predicate: str
    object_: str
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None


@dataclass
class MemoryStatus:
    """Palace status snapshot."""
    available: bool
    total_drawers: int = 0
    wings: Dict[str, int] = field(default_factory=dict)
    palace_path: str = ""
    error: Optional[str] = None


@dataclass
class MemoryServiceConfig:
    """Configuration for the memory service."""
    palace_path: Optional[str] = None
    default_wing: str = "wing_clicky"
    conversations_room: str = "conversations"
    knowledge_room: str = "knowledge"
    max_search_results: int = 3
    max_distance: float = 1.2
    enabled: bool = True


# ── Service ───────────────────────────────────────────────────────────────────

class MemoryService:
    """
    Microservice wrapper around MemPalace.

    Thread-safe. All public methods catch exceptions internally and degrade
    gracefully so the caller never needs try/except around memory operations.
    """

    def __init__(self, config: Optional[MemoryServiceConfig] = None) -> None:
        self._config = config or MemoryServiceConfig()
        self._lock = threading.Lock()
        self._backend = None  # Lazy-loaded ChromaBackend client
        self._collection = None
        self._kg = None  # Lazy-loaded KnowledgeGraph
        self._mempalace_available: Optional[bool] = None
        self._initialization_error: Optional[str] = None

    # ── Public API ────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Check if MemPalace/ChromaDB is installed and importable."""
        if self._mempalace_available is not None:
            return self._mempalace_available

        if not self._config.enabled:
            self._mempalace_available = False
            self._initialization_error = "Memory service disabled by config"
            return False

        try:
            import chromadb  # noqa: F401
            self._mempalace_available = True
        except ImportError:
            self._mempalace_available = False
            self._initialization_error = "chromadb package not installed (pip install mempalace)"
        return self._mempalace_available

    def get_status(self) -> MemoryStatus:
        """Get palace status. Safe to call even if mempalace is not installed."""
        if not self.is_available():
            return MemoryStatus(
                available=False,
                error=self._initialization_error,
            )

        try:
            collection = self._get_collection()
            if collection is None:
                return MemoryStatus(
                    available=False,
                    error="Palace not initialized. Run: mempalace init <dir>",
                )

            count = collection.count()
            palace_path = self._resolve_palace_path()

            # Gather wing counts
            wings: Dict[str, int] = {}
            all_meta = self._fetch_all_metadata(collection)
            for meta in all_meta:
                w = meta.get("wing", "unknown")
                wings[w] = wings.get(w, 0) + 1

            return MemoryStatus(
                available=True,
                total_drawers=count,
                wings=wings,
                palace_path=str(palace_path),
            )
        except Exception as exc:
            return MemoryStatus(available=False, error=str(exc))

    def retrieve_context(
        self,
        query: str,
        limit: Optional[int] = None,
        wing: Optional[str] = None,
        room: Optional[str] = None,
    ) -> List[MemoryResult]:
        """
        Semantic search for memories relevant to the query.

        Returns an empty list if mempalace is unavailable or search fails.
        """
        if not self.is_available() or not query.strip():
            return []

        search_limit = limit or self._config.max_search_results

        try:
            collection = self._get_collection()
            if collection is None:
                return []

            where = self._build_where_filter(wing, room)
            results = collection.query(
                query_texts=[query],
                n_results=search_limit,
                include=["metadatas", "documents", "distances"],
                where=where,
            )

            if not results["ids"] or not results["ids"][0]:
                return []

            memories: List[MemoryResult] = []
            for i, drawer_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                if distance > self._config.max_distance:
                    continue

                similarity = round(1.0 - distance, 3)
                meta = results["metadatas"][0][i]
                doc = results["documents"][0][i]

                memories.append(MemoryResult(
                    content=doc,
                    wing=meta.get("wing", ""),
                    room=meta.get("room", ""),
                    similarity=similarity,
                    drawer_id=drawer_id,
                ))

            return memories

        except Exception as exc:
            logger.warning("Memory retrieval failed: %s", exc)
            return []

    def store_exchange(
        self,
        user_text: str,
        assistant_text: str,
        topic: Optional[str] = None,
    ) -> Optional[str]:
        """
        Store a conversation exchange in the palace.

        Returns the drawer_id on success, None on failure or unavailability.
        """
        if not self.is_available():
            return None

        if not user_text.strip() or not assistant_text.strip():
            return None

        content = self._format_exchange(user_text, assistant_text)
        wing = self._config.default_wing
        room = topic or self._config.conversations_room

        try:
            collection = self._get_collection(create=True)
            if collection is None:
                return None

            drawer_id = self._make_drawer_id(wing, room, content)
            now = datetime.now()

            collection.upsert(
                ids=[drawer_id],
                documents=[content],
                metadatas=[{
                    "wing": wing,
                    "room": room,
                    "source_file": "clicky_voice",
                    "chunk_index": 0,
                    "added_by": "clicky_memory_service",
                    "filed_at": now.isoformat(),
                    "type": "conversation_exchange",
                }],
            )

            logger.info("Stored exchange: %s → %s/%s", drawer_id, wing, room)
            return drawer_id

        except Exception as exc:
            logger.warning("Failed to store exchange: %s", exc)
            return None

    def store_knowledge(
        self,
        subject: str,
        predicate: str,
        object_: str,
        valid_from: Optional[str] = None,
    ) -> bool:
        """
        Add a fact to the knowledge graph.

        Returns True on success, False on failure or unavailability.
        """
        if not self.is_available():
            return False

        if not subject.strip() or not predicate.strip() or not object_.strip():
            return False

        try:
            kg = self._get_knowledge_graph()
            if kg is None:
                return False

            kg.add_triple(subject, predicate, object_, valid_from=valid_from)
            logger.info("Stored fact: %s → %s → %s", subject, predicate, object_)
            return True

        except Exception as exc:
            logger.warning("Failed to store knowledge: %s", exc)
            return False

    def query_knowledge(
        self,
        entity: str,
        as_of: Optional[str] = None,
    ) -> List[KnowledgeFact]:
        """
        Query the knowledge graph for an entity's relationships.

        Returns an empty list if unavailable or query fails.
        """
        if not self.is_available() or not entity.strip():
            return []

        try:
            kg = self._get_knowledge_graph()
            if kg is None:
                return []

            raw_facts = kg.query_entity(entity, as_of=as_of)
            facts: List[KnowledgeFact] = []
            for raw in raw_facts:
                facts.append(KnowledgeFact(
                    subject=raw.get("subject", ""),
                    predicate=raw.get("predicate", ""),
                    object_=raw.get("object", ""),
                    valid_from=raw.get("valid_from"),
                    valid_to=raw.get("valid_to"),
                ))
            return facts

        except Exception as exc:
            logger.warning("Knowledge query failed: %s", exc)
            return []

    def build_memory_context_block(self, query: str) -> str:
        """
        Retrieve relevant memories and format them as a context block
        suitable for injection into the system prompt.

        Returns an empty string if no relevant memories are found.
        """
        memories = self.retrieve_context(query)
        if not memories:
            return ""

        lines = ["\n[memory context — relevant past interactions]:"]
        for i, mem in enumerate(memories, 1):
            # Truncate long memories to keep prompt size reasonable
            content_preview = mem.content[:500]
            if len(mem.content) > 500:
                content_preview += "..."
            lines.append(
                f"  {i}. [{mem.wing}/{mem.room}] (similarity: {mem.similarity}): "
                f"{content_preview}"
            )
        lines.append("[end memory context]")
        return "\n".join(lines)

    # ── Internal helpers ──────────────────────────────────────────────────

    def _resolve_palace_path(self) -> str:
        """Resolve the palace path from config, env, or default."""
        if self._config.palace_path:
            return self._config.palace_path

        env_path = os.environ.get("MEMPALACE_PALACE_PATH", "").strip()
        if env_path:
            return env_path

        # Fall back to mempalace's own config resolution
        try:
            from mempalace.config import MempalaceConfig
            return MempalaceConfig().palace_path
        except Exception:
            # Last resort: default location
            return str(Path.home() / ".mempalace" / "palace")

    def _get_collection(self, create: bool = False):
        """Get or create the ChromaDB collection. Thread-safe."""
        with self._lock:
            if self._collection is not None and not create:
                return self._collection

            try:
                import chromadb

                palace_path = self._resolve_palace_path()
                os.makedirs(palace_path, exist_ok=True)

                if not create and not os.path.isfile(
                    os.path.join(palace_path, "chroma.sqlite3")
                ):
                    return None

                if self._backend is None:
                    self._backend = chromadb.PersistentClient(path=palace_path)

                if create:
                    raw_collection = self._backend.get_or_create_collection(
                        "mempalace", metadata={"hnsw:space": "cosine"}
                    )
                else:
                    raw_collection = self._backend.get_collection("mempalace")

                self._collection = raw_collection
                return self._collection

            except Exception as exc:
                logger.warning("Failed to get collection: %s", exc)
                return None

    def _get_knowledge_graph(self):
        """Get or create the KnowledgeGraph instance. Thread-safe."""
        with self._lock:
            if self._kg is not None:
                return self._kg

            try:
                from mempalace.knowledge_graph import KnowledgeGraph

                palace_path = self._resolve_palace_path()
                if self._config.palace_path:
                    db_path = os.path.join(palace_path, "knowledge_graph.sqlite3")
                    self._kg = KnowledgeGraph(db_path=db_path)
                else:
                    self._kg = KnowledgeGraph()

                return self._kg

            except Exception as exc:
                logger.warning("Failed to init knowledge graph: %s", exc)
                return None

    def _fetch_all_metadata(self, collection, where=None) -> List[Dict[str, Any]]:
        """Paginate collection.get() to avoid the 10K truncation limit."""
        total = collection.count()
        all_meta: List[Dict[str, Any]] = []
        offset = 0
        while offset < total:
            kwargs = {"include": ["metadatas"], "limit": 1000, "offset": offset}
            if where:
                kwargs["where"] = where
            batch = collection.get(**kwargs)
            if not batch["metadatas"]:
                break
            all_meta.extend(batch["metadatas"])
            offset += len(batch["metadatas"])
        return all_meta

    def _build_where_filter(
        self,
        wing: Optional[str] = None,
        room: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Build a ChromaDB where filter from optional wing/room."""
        conditions = []
        if wing:
            conditions.append({"wing": wing})
        if room:
            conditions.append({"room": room})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    @staticmethod
    def _format_exchange(user_text: str, assistant_text: str) -> str:
        """Format a conversation exchange for storage."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        return (
            f"[{timestamp}]\n"
            f"User: {user_text}\n"
            f"Clicky: {assistant_text}"
        )

    @staticmethod
    def _make_drawer_id(wing: str, room: str, content: str) -> str:
        """Generate a deterministic drawer ID."""
        content_hash = hashlib.sha256(
            (wing + room + content).encode()
        ).hexdigest()[:24]
        return f"drawer_{wing}_{room}_{content_hash}"
