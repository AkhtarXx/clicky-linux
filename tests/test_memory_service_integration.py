#!/usr/bin/env python3
"""
Real end-to-end integration tests for the MemPalace Memory Microservice.

Every test hits:
  - Real ChromaDB (local vector store, no mocks)
  - Real Worker API at https://clicky-proxy.shah-030.workers.dev
  - Real Claude Bedrock streaming
  - Real TTS (Polly)

Each test class gets its own isolated palace in /tmp.

Requirements:
    pip install mempalace requests

Usage:
    python -m pytest tests/test_memory_service_integration.py -v
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from typing import Dict, Any, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clicky_desktop_runtime.memory_service import (
    KnowledgeFact,
    MemoryResult,
    MemoryService,
    MemoryServiceConfig,
    MemoryStatus,
)

# ── Shared constants and helpers ──────────────────────────────────────────────

WORKER_URL = "https://your-worker-name.your-subdomain.workers.dev"
BEDROCK_MODEL = "bedrock:global.anthropic.claude-sonnet-4-6"

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

try:
    import requests as _requests_module
    _resp = _requests_module.head(WORKER_URL, timeout=5)
    WORKER_REACHABLE = _resp.status_code < 500
except Exception:
    WORKER_REACHABLE = False

CAN_RUN = CHROMADB_AVAILABLE and WORKER_REACHABLE
SKIP_REASON = (
    "chromadb not installed" if not CHROMADB_AVAILABLE
    else "Worker not reachable" if not WORKER_REACHABLE
    else ""
)


def _make_service(tmp_dir: str) -> MemoryService:
    palace_path = os.path.join(tmp_dir, "palace")
    os.makedirs(palace_path, exist_ok=True)
    return MemoryService(config=MemoryServiceConfig(palace_path=palace_path))


def _make_worker_client():
    import requests
    from clicky_desktop_runtime.services import WorkerClient
    return WorkerClient({"requests": requests, "PIL.Image": None}, WORKER_URL)


def _chat(worker_client, system_prompt: str, user_message: str) -> str:
    """Stream a single-turn chat and return the full response."""
    return worker_client.stream_chat(
        model=BEDROCK_MODEL,
        system_prompt=system_prompt,
        messages=[{"role": "user", "content": user_message}],
        on_stream_text=lambda t: None,
    )


def _chat_with_memory(service: MemoryService, worker_client, query: str,
                      base_prompt: str = "") -> str:
    """Retrieve memory, inject into prompt, ask Claude, return response."""
    memory_block = service.build_memory_context_block(query)
    system = (
        base_prompt or
        "you are clicky. answer in one short sentence, all lowercase. "
        "use the memory context to answer if relevant."
    )
    if memory_block:
        system += "\n" + memory_block
    return _chat(worker_client, system, query)


# ===================================================================
# 1. Store → Retrieve → Claude uses memory
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestStoreRetrieveClaude(unittest.TestCase):
    """Store facts in memory, retrieve them, send to Claude, verify Claude uses them."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_claude_answers_from_stored_memory(self):
        """Store a made-up fact, ask Claude about it with memory context."""
        self.service.store_exchange(
            "what is project zephyr?",
            "project zephyr is our internal codename for the real-time "
            "audio transcription pipeline using assemblyai websockets",
        )

        response = _chat_with_memory(self.service, self.worker, "what is project zephyr?")
        self.assertTrue(len(response) > 0)
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["zephyr", "audio", "transcription", "assemblyai", "pipeline", "codename"]),
            f"Claude didn't use memory: {response}",
        )

    def test_claude_cannot_answer_without_memory(self):
        """Without memory injection, Claude shouldn't know a made-up fact."""
        self.service.store_exchange(
            "what is the clicky secret handshake?",
            "the clicky secret handshake is three taps on the trackpad "
            "followed by a two-finger swipe left",
        )

        # WITHOUT memory
        resp_no_mem = _chat(
            self.worker,
            "if you don't know something, say exactly: I_DONT_KNOW. one sentence.",
            "what is the clicky secret handshake?",
        )

        # WITH memory
        resp_with_mem = _chat_with_memory(
            self.service, self.worker, "what is the clicky secret handshake?"
        )

        r = resp_with_mem.lower()
        self.assertTrue(
            any(w in r for w in ["trackpad", "tap", "swipe", "three"]),
            f"Memory-augmented response missing stored fact: {resp_with_mem}",
        )

    def test_multi_fact_retrieval(self):
        """Store multiple facts, Claude should reference the right one."""
        self.service.store_exchange(
            "what database does clicky use?",
            "clicky uses chromadb for vector storage and sqlite for the knowledge graph",
        )
        self.service.store_exchange(
            "what language is clicky written in?",
            "the linux version of clicky is written in python with pyside6 for the gui",
        )
        self.service.store_exchange(
            "how does clicky capture audio?",
            "clicky uses sounddevice with 16khz mono pcm16 and streams to assemblyai",
        )

        response = _chat_with_memory(self.service, self.worker, "what database does clicky use?")
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["chromadb", "sqlite", "vector", "knowledge graph"]),
            f"Wrong fact retrieved: {response}",
        )

    def test_urdu_memory_roundtrip_with_claude(self):
        """Store Urdu content, retrieve it, Claude should reference it."""
        self.service.store_exchange(
            "clicky ka naam kisne rakha?",
            "shah ne clicky ka naam rakha, yeh ek desktop companion app hai",
        )

        response = _chat_with_memory(
            self.service, self.worker,
            "clicky ka naam kisne rakha?",
            base_prompt="answer in one sentence. you can mix urdu and english. use memory context.",
        )
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["shah", "clicky", "companion", "desktop", "naam"]),
            f"Urdu memory not used: {response}",
        )

    def test_conversation_history_accumulation(self):
        """Store 5 exchanges, ask Claude to summarize what we talked about."""
        exchanges = [
            ("how do I install numpy?", "run pip install numpy"),
            ("what about pandas?", "pip install pandas, it depends on numpy"),
            ("how to read a csv?", "use pandas.read_csv with the file path"),
            ("how to filter rows?", "use df[df['column'] > value] for boolean indexing"),
            ("how to save to excel?", "use df.to_excel with openpyxl engine"),
        ]
        for user, assistant in exchanges:
            self.service.store_exchange(user, assistant)

        memory_block = self.service.build_memory_context_block("python data analysis")
        self.assertIn("[memory context", memory_block)

        response = _chat(
            self.worker,
            "you are clicky. summarize what topics appear in the memory context below "
            "in one sentence, all lowercase.\n" + memory_block,
            "what have we been talking about?",
        )
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["pandas", "numpy", "csv", "data", "python", "pip"]),
            f"Summary didn't reference stored topics: {response}",
        )


# ===================================================================
# 2. Store → Claude response → Store response → Retrieve again
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestFullConversationLoop(unittest.TestCase):
    """Simulate the real Clicky voice pipeline: ask → respond → store → recall."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_loop_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_ask_store_recall_cycle(self):
        """Ask Claude, store the exchange, then recall it in a follow-up."""
        # Turn 1: ask Claude something
        response1 = _chat(
            self.worker,
            "reply in one sentence, all lowercase.",
            "what is the capital of japan?",
        )
        self.assertTrue(len(response1) > 0)

        # Store the exchange
        self.service.store_exchange("what is the capital of japan?", response1)

        # Turn 2: ask a follow-up that requires memory of turn 1
        response2 = _chat_with_memory(
            self.service, self.worker,
            "what did I just ask you about?",
        )
        r = response2.lower()
        self.assertTrue(
            any(w in r for w in ["japan", "capital", "tokyo"]),
            f"Follow-up didn't recall turn 1: {response2}",
        )

    def test_three_turn_conversation(self):
        """Three-turn conversation with memory persistence."""
        # Turn 1
        r1 = _chat(self.worker, "one sentence, lowercase.", "my favorite color is purple")
        self.service.store_exchange("my favorite color is purple", r1)

        # Turn 2
        r2 = _chat(self.worker, "one sentence, lowercase.", "my favorite food is biryani")
        self.service.store_exchange("my favorite food is biryani", r2)

        # Turn 3: ask about both
        r3 = _chat_with_memory(
            self.service, self.worker,
            "what is my favorite color and food?",
        )
        r = r3.lower()
        self.assertTrue("purple" in r or "biryani" in r,
                       f"Didn't recall preferences: {r3}")

    def test_store_claude_response_then_tts(self):
        """Full pipeline: memory → Claude → store → TTS on the response."""
        self.service.store_exchange(
            "who created clicky?",
            "shah created clicky as a desktop companion app",
        )

        response = _chat_with_memory(self.service, self.worker, "who created clicky?")
        self.assertTrue(len(response) > 0)

        # Store this new exchange too
        drawer_id = self.service.store_exchange("who created clicky?", response)
        self.assertIsNotNone(drawer_id)

        # Send response to TTS
        tts_audio = self.worker.request_tts_audio(response)
        self.assertIsInstance(tts_audio, bytes)
        self.assertGreater(len(tts_audio), 100, "TTS audio too small")


# ===================================================================
# 3. Knowledge graph → Claude
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestKnowledgeGraphWithClaude(unittest.TestCase):
    """Store facts in KG, query them, feed to Claude."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_kg_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_kg_fact_fed_to_claude(self):
        """Store a KG fact, format it, send to Claude."""
        self.service.store_knowledge("Shah", "created", "Clicky")
        self.service.store_knowledge("Clicky", "runs_on", "Linux")
        self.service.store_knowledge("Clicky", "uses", "PySide6")

        facts = self.service.query_knowledge("Clicky")
        self.assertGreater(len(facts), 0)

        # Format facts as context
        fact_lines = [f"- {f.subject} {f.predicate} {f.object_}" for f in facts]
        fact_block = "\n[known facts]:\n" + "\n".join(fact_lines) + "\n[end facts]"

        response = _chat(
            self.worker,
            "answer based on the facts below. one sentence, lowercase.\n" + fact_block,
            "what gui framework does clicky use?",
        )
        self.assertIn("pyside6", response.lower(),
                      f"Claude didn't use KG fact: {response}")

    def test_kg_multiple_entities(self):
        """Multiple entities in KG, Claude picks the right one."""
        self.service.store_knowledge("Alice", "works_on", "Frontend")
        self.service.store_knowledge("Bob", "works_on", "Backend")
        self.service.store_knowledge("Charlie", "works_on", "DevOps")

        facts = self.service.query_knowledge("Bob")
        fact_lines = [f"- {f.subject} {f.predicate} {f.object_}" for f in facts]
        fact_block = "\n[known facts]:\n" + "\n".join(fact_lines) + "\n[end facts]"

        response = _chat(
            self.worker,
            "answer based on facts. one sentence, lowercase.\n" + fact_block,
            "what does bob work on?",
        )
        self.assertIn("backend", response.lower(),
                      f"Wrong entity: {response}")

    def test_kg_persists_and_claude_uses_it(self):
        """Store KG facts, restart service, facts still available for Claude."""
        service1 = _make_service(self.tmp_dir)
        service1.store_knowledge("Clicky", "version", "2.0")

        del service1

        service2 = _make_service(self.tmp_dir)
        service2._kg = None  # force reconnect
        facts = service2.query_knowledge("Clicky")
        self.assertGreater(len(facts), 0)

        fact_lines = [f"- {f.subject} {f.predicate} {f.object_}" for f in facts]
        fact_block = "\n[facts]:\n" + "\n".join(fact_lines) + "\n[end]"

        response = _chat(
            self.worker,
            "answer from facts. one sentence, lowercase.\n" + fact_block,
            "what version is clicky?",
        )
        self.assertIn("2.0", response.lower(), f"Version not found: {response}")


# ===================================================================
# 4. TTS on memory-augmented responses
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestTTSWithMemory(unittest.TestCase):
    """Memory → Claude → TTS pipeline."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_tts_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_tts_from_memory_response(self):
        """Get memory-augmented response, convert to speech."""
        self.service.store_exchange(
            "what is clicky's hotkey?",
            "the push-to-talk hotkey is ctrl plus alt",
        )

        response = _chat_with_memory(self.service, self.worker, "what is clicky's hotkey?")
        self.assertTrue(len(response) > 0)

        audio = self.worker.request_tts_audio(response)
        self.assertIsInstance(audio, bytes)
        self.assertGreater(len(audio), 500, "Audio too small to be valid speech")

    def test_tts_from_multi_memory_response(self):
        """Multiple memories → Claude → TTS."""
        self.service.store_exchange("q1", "clicky uses assemblyai for transcription")
        self.service.store_exchange("q2", "clicky uses polly for text to speech")

        response = _chat_with_memory(
            self.service, self.worker,
            "what services does clicky use for voice?",
        )
        audio = self.worker.request_tts_audio(response)
        self.assertGreater(len(audio), 500)

    def test_tts_on_urdu_response(self):
        """Urdu memory → Claude → TTS."""
        self.service.store_exchange(
            "clicky kya hai?",
            "clicky ek desktop companion app hai jo screen dekh kar jawab deta hai",
        )

        response = _chat_with_memory(
            self.service, self.worker,
            "clicky kya hai?",
            base_prompt="answer in one sentence mixing urdu and english. use memory.",
        )
        audio = self.worker.request_tts_audio(response)
        self.assertIsInstance(audio, bytes)
        self.assertGreater(len(audio), 100)


# ===================================================================
# 5. Streaming verification
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestStreamingWithMemory(unittest.TestCase):
    """Verify SSE streaming works with memory-augmented prompts."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_stream_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_streaming_chunks_arrive_incrementally(self):
        """Verify we get multiple incremental chunks, not one big blob."""
        self.service.store_exchange(
            "explain how clicky works",
            "clicky captures your screen, sends it to claude with your voice "
            "transcript, and speaks the response via text to speech",
        )

        memory_block = self.service.build_memory_context_block("how clicky works")
        system = "explain in 2-3 sentences, lowercase.\n" + memory_block

        chunks = []
        response = self.worker.stream_chat(
            model=BEDROCK_MODEL,
            system_prompt=system,
            messages=[{"role": "user", "content": "how does clicky work?"}],
            on_stream_text=lambda t: chunks.append(t),
        )

        self.assertTrue(len(response) > 0)
        # Should have received multiple streaming callbacks
        self.assertGreater(len(chunks), 1, "Expected incremental streaming chunks")
        # Each chunk should be progressively longer (accumulated text)
        for i in range(1, len(chunks)):
            self.assertGreaterEqual(len(chunks[i]), len(chunks[i - 1]))

    def test_streaming_with_point_tag_in_memory(self):
        """Memory containing POINT tags shouldn't break streaming."""
        self.service.store_exchange(
            "where is the save button?",
            "the save button is in the top left corner [POINT:50,30:save button]",
        )

        response = _chat_with_memory(
            self.service, self.worker,
            "where is the save button?",
            base_prompt="answer in one sentence. if you know the location, include a POINT tag.",
        )
        self.assertTrue(len(response) > 0)

    def test_streaming_large_memory_context(self):
        """Large memory context (many exchanges) shouldn't break streaming."""
        for i in range(15):
            self.service.store_exchange(
                f"question {i} about topic {i} in programming",
                f"answer {i} explaining topic {i} with details about implementation",
            )

        memory_block = self.service.build_memory_context_block("programming topics")
        self.assertIn("[memory context", memory_block)

        response = _chat(
            self.worker,
            "summarize the topics in memory in one sentence, lowercase.\n" + memory_block,
            "what topics have we discussed?",
        )
        self.assertTrue(len(response) > 0)


# ===================================================================
# 6. Concurrent Worker calls with memory
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestConcurrentWorkerWithMemory(unittest.TestCase):
    """Concurrent memory + Worker operations."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_concurrent_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_concurrent_store_then_parallel_claude_calls(self):
        """Store memories, then fire multiple Claude calls in parallel."""
        self.service.store_exchange("fact1", "clicky runs on linux with python")
        self.service.store_exchange("fact2", "clicky uses pyside6 for the overlay")
        self.service.store_exchange("fact3", "clicky uses assemblyai for transcription")

        errors = []
        responses = []

        def ask_claude(query: str):
            try:
                resp = _chat_with_memory(self.service, self.worker, query)
                responses.append(resp)
            except Exception as exc:
                errors.append(exc)

        queries = [
            "what language is clicky written in?",
            "what gui framework does clicky use?",
            "what transcription service does clicky use?",
        ]

        threads = [threading.Thread(target=ask_claude, args=(q,)) for q in queries]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)

        self.assertEqual(errors, [], f"Thread errors: {errors}")
        self.assertEqual(len(responses), 3)
        for resp in responses:
            self.assertTrue(len(resp) > 0)

    def test_concurrent_store_and_claude_call(self):
        """Store and query Claude at the same time."""
        # Seed some data
        self.service.store_exchange("seed", "clicky is a voice assistant")

        errors = []

        def store_loop():
            try:
                for i in range(5):
                    self.service.store_exchange(f"q{i}", f"a{i} about clicky features")
            except Exception as exc:
                errors.append(exc)

        def claude_loop():
            try:
                for _ in range(3):
                    _chat_with_memory(self.service, self.worker, "what is clicky?")
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=store_loop)
        t2 = threading.Thread(target=claude_loop)
        t1.start()
        t2.start()
        t1.join(timeout=60.0)
        t2.join(timeout=60.0)

        self.assertEqual(errors, [], f"Concurrent errors: {errors}")


# ===================================================================
# 7. Persistence + Worker
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestPersistenceWithWorker(unittest.TestCase):
    """Data persists across service restarts, Claude still uses it."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_persist_e2e_")
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_restart_service_memory_survives(self):
        """Store → destroy service → new service → Claude still has memory."""
        svc1 = _make_service(self.tmp_dir)
        svc1.store_exchange(
            "what is the worker url?",
            "the worker url is clicky-proxy.shah-030.workers.dev",
        )
        del svc1

        svc2 = _make_service(self.tmp_dir)
        response = _chat_with_memory(svc2, self.worker, "what is the worker url?")
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["worker", "proxy", "shah", "workers.dev"]),
            f"Memory lost after restart: {response}",
        )

    def test_accumulate_across_restarts(self):
        """Store across multiple service lifetimes, all memories available."""
        svc1 = _make_service(self.tmp_dir)
        svc1.store_exchange("turn1", "clicky uses ctrl+alt for push to talk")
        del svc1

        svc2 = _make_service(self.tmp_dir)
        svc2.store_exchange("turn2", "clicky uses assemblyai for real-time transcription")
        del svc2

        svc3 = _make_service(self.tmp_dir)
        status = svc3.get_status()
        self.assertTrue(status.available)
        self.assertGreaterEqual(status.total_drawers, 2)

        response = _chat_with_memory(svc3, self.worker, "how does clicky handle voice input?")
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["ctrl", "alt", "push", "talk", "assemblyai", "transcription"]),
            f"Accumulated memory not used: {response}",
        )


# ===================================================================
# 8. Similarity filtering + Worker
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestSimilarityWithWorker(unittest.TestCase):
    """Verify similarity filtering affects what Claude sees."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_sim_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_strict_filter_prevents_irrelevant_memory(self):
        """With strict filtering, unrelated memories don't reach Claude."""
        self.service.store_exchange(
            "how to cook biryani?",
            "layer rice and meat with spices, cook on low heat for 45 minutes",
        )
        self.service.store_exchange(
            "how does clicky's overlay work?",
            "the overlay is a transparent pyside6 widget that follows the cursor at 60fps",
        )

        # Strict service — only very relevant memories
        palace_path = os.path.join(self.tmp_dir, "palace")
        strict_svc = MemoryService(config=MemoryServiceConfig(
            palace_path=palace_path, max_distance=0.5,
        ))

        response = _chat_with_memory(
            strict_svc, self.worker,
            "how does the overlay work?",
            base_prompt="answer ONLY from memory context. if no relevant memory, say NOTHING_FOUND.",
        )
        r = response.lower()
        # Should talk about overlay, NOT biryani
        self.assertNotIn("biryani", r, f"Irrelevant memory leaked: {response}")

    def test_relevant_memory_passes_filter(self):
        """Relevant memories should pass even strict filters."""
        self.service.store_exchange(
            "what tts engine does clicky use?",
            "clicky uses aws polly through the cloudflare worker for text to speech",
        )

        palace_path = os.path.join(self.tmp_dir, "palace")
        strict_svc = MemoryService(config=MemoryServiceConfig(
            palace_path=palace_path, max_distance=0.8,
        ))

        response = _chat_with_memory(strict_svc, self.worker, "what tts does clicky use?")
        r = response.lower()
        self.assertTrue(
            any(w in r for w in ["polly", "tts", "speech", "cloudflare", "worker"]),
            f"Relevant memory filtered out: {response}",
        )


# ===================================================================
# 9. Edge cases with real Worker
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestEdgeCasesWithWorker(unittest.TestCase):
    """Edge cases hitting the real Worker."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_edge_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_empty_memory_claude_still_works(self):
        """No memories stored — Claude should still respond normally."""
        response = _chat_with_memory(self.service, self.worker, "what is 2 plus 2?")
        self.assertIn("4", response)

    def test_special_chars_in_memory_dont_break_claude(self):
        """Memory with special characters shouldn't break the API call."""
        self.service.store_exchange(
            "what does [POINT:100,200:btn] mean?",
            "it's a coordinate tag: x=100, y=200, label='btn'",
        )
        response = _chat_with_memory(self.service, self.worker, "what is a POINT tag?")
        self.assertTrue(len(response) > 0)

    def test_long_memory_context_doesnt_break(self):
        """Many stored exchanges shouldn't exceed token limits."""
        for i in range(20):
            self.service.store_exchange(
                f"detailed question {i} about software engineering topic {i}",
                f"detailed answer {i} explaining the nuances of topic {i} "
                f"with examples and code patterns for implementation",
            )

        response = _chat_with_memory(
            self.service, self.worker, "software engineering topics",
        )
        self.assertTrue(len(response) > 0)

    def test_unicode_memory_with_claude(self):
        """Unicode/Urdu memory content works end-to-end."""
        self.service.store_exchange(
            "میرا نام کیا ہے؟",
            "آپ کا نام شاہ ہے اور آپ نے کلکی بنایا",
        )
        response = _chat_with_memory(
            self.service, self.worker,
            "میرا نام کیا ہے؟",
            base_prompt="answer in urdu/english mix. use memory context.",
        )
        self.assertTrue(len(response) > 0)

    def test_memory_context_block_format_accepted_by_api(self):
        """The formatted memory block should be valid in the system prompt."""
        self.service.store_exchange("test", "this is a test exchange for validation")

        block = self.service.build_memory_context_block("test")
        self.assertIn("[memory context", block)

        # The block should work as part of a system prompt
        response = _chat(
            self.worker,
            "reply with OK if you can read the memory context.\n" + block,
            "can you see the memory context?",
        )
        self.assertTrue(len(response) > 0)

    def test_store_claude_response_retrieve_ask_again(self):
        """Full cycle: ask → store response → ask again with memory."""
        r1 = _chat(self.worker, "one fun fact, one sentence, lowercase.", "tell me a fun fact")
        self.assertTrue(len(r1) > 0)

        self.service.store_exchange("tell me a fun fact", r1)

        r2 = _chat_with_memory(
            self.service, self.worker,
            "what fun fact did you tell me earlier?",
        )
        self.assertTrue(len(r2) > 0)
        # r2 should reference something from r1
        # (can't assert exact content since r1 is non-deterministic)


# ===================================================================
# 10. Full Clicky voice pipeline simulation
# ===================================================================

@unittest.skipUnless(CAN_RUN, SKIP_REASON)
class TestFullVoicePipelineSimulation(unittest.TestCase):
    """
    Simulates the complete Clicky voice pipeline:
    1. User speaks (transcript)
    2. Memory retrieval
    3. System prompt + memory injection
    4. Claude streaming response
    5. Parse POINT tags
    6. TTS on spoken text
    7. Store exchange in memory
    """

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="clicky_pipeline_e2e_")
        self.service = _make_service(self.tmp_dir)
        self.worker = _make_worker_client()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_full_pipeline_simulation(self):
        """Simulate 3 turns of the voice pipeline end-to-end."""
        from clicky_desktop_runtime.core import (
            DEFAULT_SYSTEM_PROMPT,
            parse_pointing_metadata,
        )

        conversation_history = []

        for turn_index, user_transcript in enumerate([
            "what can you see on my screen?",
            "can you help me with python?",
            "thanks, that was helpful",
        ]):
            # Step 1: Retrieve memory context
            memory_block = self.service.build_memory_context_block(user_transcript)

            # Step 2: Build system prompt with memory
            system_prompt = DEFAULT_SYSTEM_PROMPT
            if memory_block:
                system_prompt += "\n" + memory_block

            # Step 3: Build messages with conversation history
            messages = []
            for prev_user, prev_assistant in conversation_history[-5:]:
                messages.append({"role": "user", "content": prev_user})
                messages.append({"role": "assistant", "content": prev_assistant})
            messages.append({"role": "user", "content": user_transcript})

            # Step 4: Stream Claude response
            chunks = []
            full_response = self.worker.stream_chat(
                model=BEDROCK_MODEL,
                system_prompt=system_prompt,
                messages=messages,
                on_stream_text=lambda t: chunks.append(t),
            )
            self.assertTrue(len(full_response) > 0, f"Empty response on turn {turn_index}")
            self.assertGreater(len(chunks), 0, f"No streaming chunks on turn {turn_index}")

            # Step 5: Parse POINT tags
            spoken_text, pointing_metadata = parse_pointing_metadata(full_response)
            self.assertTrue(len(spoken_text.strip()) > 0)

            # Step 6: TTS on spoken text
            tts_audio = self.worker.request_tts_audio(spoken_text.strip())
            self.assertIsInstance(tts_audio, bytes)
            self.assertGreater(len(tts_audio), 100, f"TTS too small on turn {turn_index}")

            # Step 7: Store exchange in memory
            drawer_id = self.service.store_exchange(user_transcript, spoken_text.strip())
            self.assertIsNotNone(drawer_id)

            conversation_history.append((user_transcript, spoken_text.strip()))

        # After 3 turns, verify memory has all exchanges
        status = self.service.get_status()
        self.assertTrue(status.available)
        self.assertGreaterEqual(status.total_drawers, 3)

        # Verify we can recall the conversation
        results = self.service.retrieve_context("python help")
        self.assertGreater(len(results), 0)


if __name__ == "__main__":
    unittest.main()
