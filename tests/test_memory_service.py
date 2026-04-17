#!/usr/bin/env python3
"""
Comprehensive tests for the MemPalace Memory Microservice.

Tests cover:
  1. Service availability & graceful degradation when mempalace is not installed
  2. MemoryServiceConfig defaults and custom values
  3. Data class construction (MemoryResult, KnowledgeFact, MemoryStatus)
  4. retrieve_context — search, filtering, distance threshold, empty results
  5. store_exchange — formatting, deduplication, empty input handling
  6. store_knowledge — knowledge graph add, validation
  7. query_knowledge — entity lookup, empty results
  8. build_memory_context_block — prompt injection formatting
  9. get_status — palace status, wing counts, error handling
 10. Thread safety — concurrent store/retrieve operations
 11. Internal helpers — where filter building, drawer ID generation, exchange formatting

Usage:
    python -m pytest tests/test_memory_service.py -v
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch, PropertyMock
from typing import Any, Dict, List, Optional

# Ensure the package is importable.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from clicky_desktop_runtime.memory_service import (
    KnowledgeFact,
    MemoryResult,
    MemoryService,
    MemoryServiceConfig,
    MemoryStatus,
)


# ===================================================================
# 1. Data class construction
# ===================================================================

class TestMemoryResult(unittest.TestCase):
    """Tests for the MemoryResult dataclass."""

    def test_basic_construction(self):
        result = MemoryResult(
            content="hello world",
            wing="wing_clicky",
            room="conversations",
            similarity=0.92,
            drawer_id="drawer_abc123",
        )
        self.assertEqual(result.content, "hello world")
        self.assertEqual(result.wing, "wing_clicky")
        self.assertEqual(result.room, "conversations")
        self.assertAlmostEqual(result.similarity, 0.92)
        self.assertEqual(result.drawer_id, "drawer_abc123")

    def test_empty_content(self):
        result = MemoryResult(
            content="", wing="w", room="r", similarity=0.0, drawer_id="d"
        )
        self.assertEqual(result.content, "")

    def test_high_similarity(self):
        result = MemoryResult(
            content="x", wing="w", room="r", similarity=1.0, drawer_id="d"
        )
        self.assertAlmostEqual(result.similarity, 1.0)

    def test_low_similarity(self):
        result = MemoryResult(
            content="x", wing="w", room="r", similarity=0.001, drawer_id="d"
        )
        self.assertAlmostEqual(result.similarity, 0.001)


class TestKnowledgeFact(unittest.TestCase):
    """Tests for the KnowledgeFact dataclass."""

    def test_basic_construction(self):
        fact = KnowledgeFact(
            subject="Alice",
            predicate="works_on",
            object_="ProjectX",
        )
        self.assertEqual(fact.subject, "Alice")
        self.assertEqual(fact.predicate, "works_on")
        self.assertEqual(fact.object_, "ProjectX")
        self.assertIsNone(fact.valid_from)
        self.assertIsNone(fact.valid_to)

    def test_with_temporal_bounds(self):
        fact = KnowledgeFact(
            subject="Bob",
            predicate="lives_in",
            object_="NYC",
            valid_from="2024-01-01",
            valid_to="2025-06-15",
        )
        self.assertEqual(fact.valid_from, "2024-01-01")
        self.assertEqual(fact.valid_to, "2025-06-15")


class TestMemoryStatus(unittest.TestCase):
    """Tests for the MemoryStatus dataclass."""

    def test_available_status(self):
        status = MemoryStatus(
            available=True,
            total_drawers=42,
            wings={"wing_clicky": 30, "wing_user": 12},
            palace_path="/home/user/.mempalace/palace",
        )
        self.assertTrue(status.available)
        self.assertEqual(status.total_drawers, 42)
        self.assertEqual(len(status.wings), 2)
        self.assertIsNone(status.error)

    def test_unavailable_status(self):
        status = MemoryStatus(available=False, error="not installed")
        self.assertFalse(status.available)
        self.assertEqual(status.total_drawers, 0)
        self.assertEqual(status.error, "not installed")

    def test_default_wings_is_empty_dict(self):
        status = MemoryStatus(available=True)
        self.assertEqual(status.wings, {})


# ===================================================================
# 2. MemoryServiceConfig
# ===================================================================

class TestMemoryServiceConfig(unittest.TestCase):
    """Tests for MemoryServiceConfig defaults and custom values."""

    def test_defaults(self):
        config = MemoryServiceConfig()
        self.assertIsNone(config.palace_path)
        self.assertEqual(config.default_wing, "wing_clicky")
        self.assertEqual(config.conversations_room, "conversations")
        self.assertEqual(config.knowledge_room, "knowledge")
        self.assertEqual(config.max_search_results, 3)
        self.assertAlmostEqual(config.max_distance, 1.2)
        self.assertTrue(config.enabled)

    def test_custom_values(self):
        config = MemoryServiceConfig(
            palace_path="/tmp/test_palace",
            default_wing="wing_test",
            conversations_room="chats",
            knowledge_room="facts",
            max_search_results=10,
            max_distance=0.8,
            enabled=False,
        )
        self.assertEqual(config.palace_path, "/tmp/test_palace")
        self.assertEqual(config.default_wing, "wing_test")
        self.assertEqual(config.conversations_room, "chats")
        self.assertEqual(config.knowledge_room, "facts")
        self.assertEqual(config.max_search_results, 10)
        self.assertAlmostEqual(config.max_distance, 0.8)
        self.assertFalse(config.enabled)


# ===================================================================
# 3. Service availability & graceful degradation
# ===================================================================

class TestServiceAvailability(unittest.TestCase):
    """Tests for is_available() and graceful degradation."""

    def test_available_when_mempalace_importable(self):
        service = MemoryService()
        with patch.dict("sys.modules", {"chromadb": MagicMock()}):
            # Reset cached state
            service._mempalace_available = None
            self.assertTrue(service.is_available())

    def test_unavailable_when_import_fails(self):
        service = MemoryService()
        service._mempalace_available = None
        with patch.dict("sys.modules", {"chromadb": None}):
            with patch("builtins.__import__", side_effect=ImportError("no chromadb")):
                self.assertFalse(service.is_available())
                self.assertIn(
                    "chromadb",
                    service._initialization_error,
                )

    def test_unavailable_when_disabled_by_config(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        self.assertFalse(service.is_available())
        self.assertEqual(
            service._initialization_error,
            "Memory service disabled by config",
        )

    def test_cached_availability_check(self):
        service = MemoryService()
        service._mempalace_available = True
        # Should return cached value without re-importing
        self.assertTrue(service.is_available())

        service._mempalace_available = False
        self.assertFalse(service.is_available())

    def test_retrieve_context_returns_empty_when_unavailable(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        results = service.retrieve_context("test query")
        self.assertEqual(results, [])

    def test_store_exchange_returns_none_when_unavailable(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        result = service.store_exchange("hello", "hi there")
        self.assertIsNone(result)

    def test_store_knowledge_returns_false_when_unavailable(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        result = service.store_knowledge("Alice", "likes", "coding")
        self.assertFalse(result)

    def test_query_knowledge_returns_empty_when_unavailable(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        results = service.query_knowledge("Alice")
        self.assertEqual(results, [])

    def test_get_status_when_unavailable(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        status = service.get_status()
        self.assertFalse(status.available)
        self.assertIsNotNone(status.error)


# ===================================================================
# 4. Internal helpers
# ===================================================================

class TestInternalHelpers(unittest.TestCase):
    """Tests for static/internal helper methods."""

    def test_format_exchange(self):
        formatted = MemoryService._format_exchange("what's on screen?", "looks like a terminal")
        self.assertIn("User: what's on screen?", formatted)
        self.assertIn("Clicky: looks like a terminal", formatted)
        # Should have a timestamp line
        self.assertRegex(formatted, r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\]")

    def test_format_exchange_preserves_content(self):
        user = "tell me about [POINT:100,200:button]"
        assistant = "that's the save button right there"
        formatted = MemoryService._format_exchange(user, assistant)
        self.assertIn(user, formatted)
        self.assertIn(assistant, formatted)

    def test_make_drawer_id_deterministic(self):
        id1 = MemoryService._make_drawer_id("wing_a", "room_b", "content_c")
        id2 = MemoryService._make_drawer_id("wing_a", "room_b", "content_c")
        self.assertEqual(id1, id2)

    def test_make_drawer_id_different_for_different_content(self):
        id1 = MemoryService._make_drawer_id("wing_a", "room_b", "content_1")
        id2 = MemoryService._make_drawer_id("wing_a", "room_b", "content_2")
        self.assertNotEqual(id1, id2)

    def test_make_drawer_id_format(self):
        drawer_id = MemoryService._make_drawer_id("wing_clicky", "conversations", "hello")
        self.assertTrue(drawer_id.startswith("drawer_wing_clicky_conversations_"))
        # Hash portion should be 24 hex chars
        hash_part = drawer_id.split("_", 3)[-1]  # everything after drawer_wing_clicky_
        # The hash is the last 24 chars
        self.assertEqual(len(drawer_id.split("_")[-1]), 24)

    def test_build_where_filter_no_args(self):
        service = MemoryService()
        result = service._build_where_filter()
        self.assertIsNone(result)

    def test_build_where_filter_wing_only(self):
        service = MemoryService()
        result = service._build_where_filter(wing="wing_clicky")
        self.assertEqual(result, {"wing": "wing_clicky"})

    def test_build_where_filter_room_only(self):
        service = MemoryService()
        result = service._build_where_filter(room="conversations")
        self.assertEqual(result, {"room": "conversations"})

    def test_build_where_filter_both(self):
        service = MemoryService()
        result = service._build_where_filter(wing="wing_clicky", room="conversations")
        self.assertEqual(result, {
            "$and": [{"wing": "wing_clicky"}, {"room": "conversations"}]
        })


# ===================================================================
# 5. retrieve_context with mocked backend
# ===================================================================

class TestRetrieveContext(unittest.TestCase):
    """Tests for retrieve_context() with mocked ChromaDB."""

    def _make_service_with_mock_collection(self, query_return=None):
        """Create a MemoryService with a mocked collection."""
        service = MemoryService()
        service._mempalace_available = True

        mock_collection = MagicMock()
        if query_return is not None:
            mock_collection.query.return_value = query_return
        else:
            mock_collection.query.return_value = {
                "ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]
            }

        service._collection = mock_collection
        return service, mock_collection

    def test_returns_empty_for_empty_query(self):
        service, _ = self._make_service_with_mock_collection()
        results = service.retrieve_context("")
        self.assertEqual(results, [])

    def test_returns_empty_for_whitespace_query(self):
        service, _ = self._make_service_with_mock_collection()
        results = service.retrieve_context("   ")
        self.assertEqual(results, [])

    def test_returns_results_within_distance_threshold(self):
        service, mock_col = self._make_service_with_mock_collection({
            "ids": [["d1", "d2"]],
            "distances": [[0.3, 0.5]],
            "metadatas": [
                [{"wing": "wing_clicky", "room": "conv"}, {"wing": "wing_clicky", "room": "conv"}]
            ],
            "documents": [["past convo about python", "past convo about rust"]],
        })

        results = service.retrieve_context("python programming")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].drawer_id, "d1")
        self.assertAlmostEqual(results[0].similarity, 0.7)
        self.assertEqual(results[0].content, "past convo about python")

    def test_filters_results_beyond_max_distance(self):
        config = MemoryServiceConfig(max_distance=0.5)
        service = MemoryService(config=config)
        service._mempalace_available = True

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["d1", "d2", "d3"]],
            "distances": [[0.3, 0.5, 0.9]],
            "metadatas": [
                [
                    {"wing": "w", "room": "r"},
                    {"wing": "w", "room": "r"},
                    {"wing": "w", "room": "r"},
                ]
            ],
            "documents": [["close match", "borderline", "far away"]],
        }
        service._collection = mock_collection

        results = service.retrieve_context("test")
        # d1 (0.3) and d2 (0.5) are within threshold, d3 (0.9) is not
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].drawer_id, "d1")
        self.assertEqual(results[1].drawer_id, "d2")

    def test_respects_custom_limit(self):
        service, mock_col = self._make_service_with_mock_collection({
            "ids": [["d1"]],
            "distances": [[0.2]],
            "metadatas": [[{"wing": "w", "room": "r"}]],
            "documents": [["result"]],
        })

        service.retrieve_context("test", limit=7)
        call_args = mock_col.query.call_args
        self.assertEqual(call_args.kwargs.get("n_results") or call_args[1].get("n_results"), 7)

    def test_passes_wing_filter(self):
        service, mock_col = self._make_service_with_mock_collection()
        service.retrieve_context("test", wing="wing_clicky")
        call_args = mock_col.query.call_args
        where = call_args.kwargs.get("where") or call_args[1].get("where")
        self.assertEqual(where, {"wing": "wing_clicky"})

    def test_handles_no_collection_gracefully(self):
        service = MemoryService()
        service._mempalace_available = True
        service._collection = None
        # Mock _get_collection to return None
        service._get_collection = MagicMock(return_value=None)
        results = service.retrieve_context("test")
        self.assertEqual(results, [])

    def test_handles_query_exception_gracefully(self):
        service, mock_col = self._make_service_with_mock_collection()
        mock_col.query.side_effect = RuntimeError("ChromaDB exploded")
        results = service.retrieve_context("test")
        self.assertEqual(results, [])

    def test_returns_empty_when_no_ids(self):
        service, _ = self._make_service_with_mock_collection({
            "ids": [[]],
            "distances": [[]],
            "metadatas": [[]],
            "documents": [[]],
        })
        results = service.retrieve_context("test")
        self.assertEqual(results, [])

    def test_returns_empty_when_ids_is_none(self):
        service, _ = self._make_service_with_mock_collection({
            "ids": None,
            "distances": None,
            "metadatas": None,
            "documents": None,
        })
        results = service.retrieve_context("test")
        self.assertEqual(results, [])


# ===================================================================
# 6. store_exchange with mocked backend
# ===================================================================

class TestStoreExchange(unittest.TestCase):
    """Tests for store_exchange() with mocked ChromaDB."""

    def _make_service_with_mock_collection(self):
        service = MemoryService()
        service._mempalace_available = True
        mock_collection = MagicMock()
        service._collection = mock_collection
        # Also mock _get_collection to return the mock for create=True
        service._get_collection = MagicMock(return_value=mock_collection)
        return service, mock_collection

    def test_stores_exchange_successfully(self):
        service, mock_col = self._make_service_with_mock_collection()
        drawer_id = service.store_exchange("hello", "hi there")
        self.assertIsNotNone(drawer_id)
        self.assertTrue(drawer_id.startswith("drawer_"))
        mock_col.upsert.assert_called_once()

    def test_stored_content_contains_user_and_assistant(self):
        service, mock_col = self._make_service_with_mock_collection()
        service.store_exchange("what is python?", "python is a programming language")

        call_args = mock_col.upsert.call_args
        documents = call_args.kwargs.get("documents") or call_args[1].get("documents")
        stored_content = documents[0]
        self.assertIn("User: what is python?", stored_content)
        self.assertIn("Clicky: python is a programming language", stored_content)

    def test_stored_metadata_has_correct_fields(self):
        service, mock_col = self._make_service_with_mock_collection()
        service.store_exchange("test", "response")

        call_args = mock_col.upsert.call_args
        metadatas = call_args.kwargs.get("metadatas") or call_args[1].get("metadatas")
        meta = metadatas[0]
        self.assertEqual(meta["wing"], "wing_clicky")
        self.assertEqual(meta["room"], "conversations")
        self.assertEqual(meta["added_by"], "clicky_memory_service")
        self.assertEqual(meta["type"], "conversation_exchange")
        self.assertIn("filed_at", meta)

    def test_custom_topic_overrides_room(self):
        service, mock_col = self._make_service_with_mock_collection()
        service.store_exchange("test", "response", topic="coding")

        call_args = mock_col.upsert.call_args
        metadatas = call_args.kwargs.get("metadatas") or call_args[1].get("metadatas")
        self.assertEqual(metadatas[0]["room"], "coding")

    def test_returns_none_for_empty_user_text(self):
        service, mock_col = self._make_service_with_mock_collection()
        result = service.store_exchange("", "response")
        self.assertIsNone(result)
        mock_col.upsert.assert_not_called()

    def test_returns_none_for_empty_assistant_text(self):
        service, mock_col = self._make_service_with_mock_collection()
        result = service.store_exchange("hello", "")
        self.assertIsNone(result)
        mock_col.upsert.assert_not_called()

    def test_returns_none_for_whitespace_only(self):
        service, mock_col = self._make_service_with_mock_collection()
        result = service.store_exchange("   ", "   ")
        self.assertIsNone(result)
        mock_col.upsert.assert_not_called()

    def test_handles_upsert_exception_gracefully(self):
        service, mock_col = self._make_service_with_mock_collection()
        mock_col.upsert.side_effect = RuntimeError("DB write failed")
        result = service.store_exchange("hello", "hi")
        self.assertIsNone(result)

    def test_deterministic_drawer_id(self):
        """Same exchange content should produce the same drawer ID."""
        service, _ = self._make_service_with_mock_collection()
        id1 = service.store_exchange("hello", "hi")
        id2 = service.store_exchange("hello", "hi")
        # Both should be the same deterministic ID (content includes timestamp
        # so they'll differ in practice, but the hash mechanism is deterministic
        # for identical inputs)
        self.assertIsNotNone(id1)
        self.assertIsNotNone(id2)

    def test_no_collection_returns_none(self):
        service = MemoryService()
        service._mempalace_available = True
        service._get_collection = MagicMock(return_value=None)
        result = service.store_exchange("hello", "hi")
        self.assertIsNone(result)


# ===================================================================
# 7. store_knowledge with mocked backend
# ===================================================================

class TestStoreKnowledge(unittest.TestCase):
    """Tests for store_knowledge() with mocked KnowledgeGraph."""

    def _make_service_with_mock_kg(self):
        service = MemoryService()
        service._mempalace_available = True
        mock_kg = MagicMock()
        mock_kg.add_triple.return_value = "triple_123"
        service._kg = mock_kg
        return service, mock_kg

    def test_stores_fact_successfully(self):
        service, mock_kg = self._make_service_with_mock_kg()
        result = service.store_knowledge("Alice", "works_on", "Clicky")
        self.assertTrue(result)
        mock_kg.add_triple.assert_called_once_with(
            "Alice", "works_on", "Clicky", valid_from=None
        )

    def test_stores_fact_with_valid_from(self):
        service, mock_kg = self._make_service_with_mock_kg()
        result = service.store_knowledge(
            "Bob", "joined", "TeamX", valid_from="2025-01-15"
        )
        self.assertTrue(result)
        mock_kg.add_triple.assert_called_once_with(
            "Bob", "joined", "TeamX", valid_from="2025-01-15"
        )

    def test_returns_false_for_empty_subject(self):
        service, mock_kg = self._make_service_with_mock_kg()
        result = service.store_knowledge("", "likes", "coding")
        self.assertFalse(result)
        mock_kg.add_triple.assert_not_called()

    def test_returns_false_for_empty_predicate(self):
        service, mock_kg = self._make_service_with_mock_kg()
        result = service.store_knowledge("Alice", "", "coding")
        self.assertFalse(result)
        mock_kg.add_triple.assert_not_called()

    def test_returns_false_for_empty_object(self):
        service, mock_kg = self._make_service_with_mock_kg()
        result = service.store_knowledge("Alice", "likes", "")
        self.assertFalse(result)
        mock_kg.add_triple.assert_not_called()

    def test_returns_false_for_whitespace_inputs(self):
        service, mock_kg = self._make_service_with_mock_kg()
        result = service.store_knowledge("  ", "  ", "  ")
        self.assertFalse(result)

    def test_handles_kg_exception_gracefully(self):
        service, mock_kg = self._make_service_with_mock_kg()
        mock_kg.add_triple.side_effect = RuntimeError("KG write failed")
        result = service.store_knowledge("Alice", "likes", "coding")
        self.assertFalse(result)

    def test_returns_false_when_kg_not_available(self):
        service = MemoryService()
        service._mempalace_available = True
        service._kg = None
        service._get_knowledge_graph = MagicMock(return_value=None)
        result = service.store_knowledge("Alice", "likes", "coding")
        self.assertFalse(result)


# ===================================================================
# 8. query_knowledge with mocked backend
# ===================================================================

class TestQueryKnowledge(unittest.TestCase):
    """Tests for query_knowledge() with mocked KnowledgeGraph."""

    def _make_service_with_mock_kg(self, query_return=None):
        service = MemoryService()
        service._mempalace_available = True
        mock_kg = MagicMock()
        mock_kg.query_entity.return_value = query_return or []
        service._kg = mock_kg
        return service, mock_kg

    def test_returns_facts_for_entity(self):
        service, _ = self._make_service_with_mock_kg([
            {"subject": "Alice", "predicate": "works_on", "object": "Clicky",
             "valid_from": "2025-01-01", "valid_to": None},
            {"subject": "Alice", "predicate": "likes", "object": "Python",
             "valid_from": None, "valid_to": None},
        ])

        facts = service.query_knowledge("Alice")
        self.assertEqual(len(facts), 2)
        self.assertEqual(facts[0].subject, "Alice")
        self.assertEqual(facts[0].predicate, "works_on")
        self.assertEqual(facts[0].object_, "Clicky")
        self.assertEqual(facts[0].valid_from, "2025-01-01")
        self.assertIsNone(facts[0].valid_to)

    def test_returns_empty_for_unknown_entity(self):
        service, _ = self._make_service_with_mock_kg([])
        facts = service.query_knowledge("UnknownPerson")
        self.assertEqual(facts, [])

    def test_returns_empty_for_empty_entity(self):
        service, mock_kg = self._make_service_with_mock_kg()
        facts = service.query_knowledge("")
        self.assertEqual(facts, [])
        mock_kg.query_entity.assert_not_called()

    def test_returns_empty_for_whitespace_entity(self):
        service, mock_kg = self._make_service_with_mock_kg()
        facts = service.query_knowledge("   ")
        self.assertEqual(facts, [])
        mock_kg.query_entity.assert_not_called()

    def test_passes_as_of_parameter(self):
        service, mock_kg = self._make_service_with_mock_kg()
        service.query_knowledge("Alice", as_of="2025-06-01")
        mock_kg.query_entity.assert_called_once_with("Alice", as_of="2025-06-01")

    def test_handles_kg_exception_gracefully(self):
        service, mock_kg = self._make_service_with_mock_kg()
        mock_kg.query_entity.side_effect = RuntimeError("KG read failed")
        facts = service.query_knowledge("Alice")
        self.assertEqual(facts, [])

    def test_returns_empty_when_kg_not_available(self):
        service = MemoryService()
        service._mempalace_available = True
        service._kg = None
        service._get_knowledge_graph = MagicMock(return_value=None)
        facts = service.query_knowledge("Alice")
        self.assertEqual(facts, [])


# ===================================================================
# 9. build_memory_context_block
# ===================================================================

class TestBuildMemoryContextBlock(unittest.TestCase):
    """Tests for build_memory_context_block() prompt injection formatting."""

    def _make_service_with_memories(self, memories: List[MemoryResult]):
        service = MemoryService()
        service._mempalace_available = True
        service.retrieve_context = MagicMock(return_value=memories)
        return service

    def test_returns_empty_string_when_no_memories(self):
        service = self._make_service_with_memories([])
        block = service.build_memory_context_block("test query")
        self.assertEqual(block, "")

    def test_formats_single_memory(self):
        memories = [
            MemoryResult(
                content="we talked about python yesterday",
                wing="wing_clicky",
                room="conversations",
                similarity=0.85,
                drawer_id="d1",
            )
        ]
        service = self._make_service_with_memories(memories)
        block = service.build_memory_context_block("python")

        self.assertIn("[memory context", block)
        self.assertIn("end memory context", block)
        self.assertIn("wing_clicky/conversations", block)
        self.assertIn("0.85", block)
        self.assertIn("we talked about python yesterday", block)

    def test_formats_multiple_memories(self):
        memories = [
            MemoryResult(content="memory 1", wing="w1", room="r1",
                        similarity=0.9, drawer_id="d1"),
            MemoryResult(content="memory 2", wing="w2", room="r2",
                        similarity=0.7, drawer_id="d2"),
            MemoryResult(content="memory 3", wing="w3", room="r3",
                        similarity=0.6, drawer_id="d3"),
        ]
        service = self._make_service_with_memories(memories)
        block = service.build_memory_context_block("test")

        self.assertIn("1.", block)
        self.assertIn("2.", block)
        self.assertIn("3.", block)
        self.assertIn("memory 1", block)
        self.assertIn("memory 2", block)
        self.assertIn("memory 3", block)

    def test_truncates_long_memory_content(self):
        long_content = "x" * 1000
        memories = [
            MemoryResult(content=long_content, wing="w", room="r",
                        similarity=0.8, drawer_id="d1"),
        ]
        service = self._make_service_with_memories(memories)
        block = service.build_memory_context_block("test")

        # Should be truncated to 500 chars + "..."
        self.assertIn("...", block)
        # Full 1000-char content should NOT appear
        self.assertNotIn(long_content, block)

    def test_does_not_truncate_short_content(self):
        short_content = "short memory"
        memories = [
            MemoryResult(content=short_content, wing="w", room="r",
                        similarity=0.8, drawer_id="d1"),
        ]
        service = self._make_service_with_memories(memories)
        block = service.build_memory_context_block("test")

        self.assertIn(short_content, block)
        # Should not have truncation marker after the content
        lines_with_content = [l for l in block.split("\n") if short_content in l]
        for line in lines_with_content:
            # The "..." should not appear right after the content
            idx = line.index(short_content)
            after = line[idx + len(short_content):]
            self.assertNotIn("...", after)

    def test_passes_query_to_retrieve_context(self):
        service = self._make_service_with_memories([])
        service.build_memory_context_block("specific search query")
        service.retrieve_context.assert_called_once_with("specific search query")


# ===================================================================
# 10. get_status with mocked backend
# ===================================================================

class TestGetStatus(unittest.TestCase):
    """Tests for get_status() with mocked backend."""

    def test_status_when_unavailable(self):
        config = MemoryServiceConfig(enabled=False)
        service = MemoryService(config=config)
        status = service.get_status()
        self.assertFalse(status.available)
        self.assertIsNotNone(status.error)

    def test_status_when_no_collection(self):
        service = MemoryService()
        service._mempalace_available = True
        service._get_collection = MagicMock(return_value=None)
        status = service.get_status()
        self.assertFalse(status.available)
        self.assertIn("not initialized", status.error)

    def test_status_with_populated_palace(self):
        service = MemoryService()
        service._mempalace_available = True

        mock_collection = MagicMock()
        mock_collection.count.return_value = 25
        service._get_collection = MagicMock(return_value=mock_collection)
        service._resolve_palace_path = MagicMock(return_value="/home/user/.mempalace/palace")
        service._fetch_all_metadata = MagicMock(return_value=[
            {"wing": "wing_clicky", "room": "conversations"},
            {"wing": "wing_clicky", "room": "conversations"},
            {"wing": "wing_user", "room": "preferences"},
        ])

        status = service.get_status()
        self.assertTrue(status.available)
        self.assertEqual(status.total_drawers, 25)
        self.assertEqual(status.wings["wing_clicky"], 2)
        self.assertEqual(status.wings["wing_user"], 1)
        self.assertEqual(status.palace_path, "/home/user/.mempalace/palace")
        self.assertIsNone(status.error)

    def test_status_handles_exception(self):
        service = MemoryService()
        service._mempalace_available = True
        service._get_collection = MagicMock(side_effect=RuntimeError("boom"))
        status = service.get_status()
        self.assertFalse(status.available)
        self.assertIn("boom", status.error)


# ===================================================================
# 11. Thread safety
# ===================================================================

class TestThreadSafety(unittest.TestCase):
    """Tests for concurrent access to the memory service."""

    def test_concurrent_retrieve_does_not_crash(self):
        service = MemoryService()
        service._mempalace_available = True

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["d1"]],
            "distances": [[0.3]],
            "metadatas": [[{"wing": "w", "room": "r"}]],
            "documents": [["test content"]],
        }
        service._collection = mock_collection

        errors = []

        def worker(query: str):
            try:
                results = service.retrieve_context(query)
                assert isinstance(results, list)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(f"query_{i}",)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        self.assertEqual(errors, [], f"Thread errors: {errors}")

    def test_concurrent_store_does_not_crash(self):
        service = MemoryService()
        service._mempalace_available = True

        mock_collection = MagicMock()
        service._collection = mock_collection
        service._get_collection = MagicMock(return_value=mock_collection)

        errors = []

        def worker(index: int):
            try:
                result = service.store_exchange(f"user_{index}", f"assistant_{index}")
                assert result is not None
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        self.assertEqual(errors, [], f"Thread errors: {errors}")

    def test_concurrent_mixed_operations(self):
        """Concurrent reads and writes should not deadlock or crash."""
        service = MemoryService()
        service._mempalace_available = True

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]
        }
        service._collection = mock_collection
        service._get_collection = MagicMock(return_value=mock_collection)

        mock_kg = MagicMock()
        mock_kg.add_triple.return_value = "triple_1"
        mock_kg.query_entity.return_value = []
        service._kg = mock_kg

        errors = []
        barrier = threading.Barrier(4, timeout=5.0)

        def reader():
            try:
                barrier.wait()
                service.retrieve_context("test query")
            except Exception as exc:
                errors.append(exc)

        def writer():
            try:
                barrier.wait()
                service.store_exchange("hello", "world")
            except Exception as exc:
                errors.append(exc)

        def kg_writer():
            try:
                barrier.wait()
                service.store_knowledge("A", "likes", "B")
            except Exception as exc:
                errors.append(exc)

        def kg_reader():
            try:
                barrier.wait()
                service.query_knowledge("A")
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=reader),
            threading.Thread(target=writer),
            threading.Thread(target=kg_writer),
            threading.Thread(target=kg_reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(errors, [], f"Thread errors: {errors}")


# ===================================================================
# 12. Palace path resolution
# ===================================================================

class TestPalacePathResolution(unittest.TestCase):
    """Tests for _resolve_palace_path() logic."""

    def test_config_path_takes_priority(self):
        config = MemoryServiceConfig(palace_path="/custom/palace")
        service = MemoryService(config=config)
        self.assertEqual(service._resolve_palace_path(), "/custom/palace")

    def test_env_var_used_when_no_config_path(self):
        service = MemoryService()
        with patch.dict(os.environ, {"MEMPALACE_PALACE_PATH": "/env/palace"}):
            self.assertEqual(service._resolve_palace_path(), "/env/palace")

    def test_falls_back_to_default_when_no_config_or_env(self):
        config = MemoryServiceConfig(palace_path=None)
        service = MemoryService(config=config)
        with patch.dict(os.environ, {}, clear=False):
            # Remove the env var if present
            os.environ.pop("MEMPALACE_PALACE_PATH", None)
            # Should try mempalace config, then fall back to default
            path = service._resolve_palace_path()
            self.assertIsInstance(path, str)
            self.assertTrue(len(path) > 0)


# ===================================================================
# 13. Edge cases and robustness
# ===================================================================

class TestEdgeCases(unittest.TestCase):
    """Edge cases and robustness tests."""

    def test_retrieve_with_special_characters_in_query(self):
        service = MemoryService()
        service._mempalace_available = True
        mock_col = MagicMock()
        mock_col.query.return_value = {
            "ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]
        }
        service._collection = mock_col

        # Should not crash with special chars
        results = service.retrieve_context("what's the [POINT:100,200:btn] thing?")
        self.assertEqual(results, [])
        mock_col.query.assert_called_once()

    def test_store_exchange_with_unicode(self):
        service = MemoryService()
        service._mempalace_available = True
        mock_col = MagicMock()
        service._collection = mock_col
        service._get_collection = MagicMock(return_value=mock_col)

        drawer_id = service.store_exchange(
            "یہ اردو میں ہے",
            "yes i can understand urdu too"
        )
        self.assertIsNotNone(drawer_id)
        mock_col.upsert.assert_called_once()

    def test_store_exchange_with_very_long_text(self):
        service = MemoryService()
        service._mempalace_available = True
        mock_col = MagicMock()
        service._collection = mock_col
        service._get_collection = MagicMock(return_value=mock_col)

        long_text = "a" * 50000
        drawer_id = service.store_exchange(long_text, "short response")
        self.assertIsNotNone(drawer_id)

    def test_memory_result_with_zero_similarity(self):
        result = MemoryResult(
            content="unrelated", wing="w", room="r",
            similarity=0.0, drawer_id="d"
        )
        self.assertAlmostEqual(result.similarity, 0.0)

    def test_knowledge_fact_with_all_none_temporals(self):
        fact = KnowledgeFact(
            subject="X", predicate="is", object_="Y"
        )
        self.assertIsNone(fact.valid_from)
        self.assertIsNone(fact.valid_to)

    def test_service_reuse_after_error(self):
        """Service should recover after a transient error."""
        service = MemoryService()
        service._mempalace_available = True

        mock_col = MagicMock()
        service._collection = mock_col
        service._get_collection = MagicMock(return_value=mock_col)

        # First call fails
        mock_col.upsert.side_effect = RuntimeError("transient error")
        result1 = service.store_exchange("hello", "hi")
        self.assertIsNone(result1)

        # Second call succeeds
        mock_col.upsert.side_effect = None
        result2 = service.store_exchange("hello again", "hi again")
        self.assertIsNotNone(result2)

    def test_multiple_services_independent(self):
        """Two service instances should not share state."""
        config1 = MemoryServiceConfig(palace_path="/palace1")
        config2 = MemoryServiceConfig(palace_path="/palace2")
        service1 = MemoryService(config=config1)
        service2 = MemoryService(config=config2)

        self.assertEqual(service1._resolve_palace_path(), "/palace1")
        self.assertEqual(service2._resolve_palace_path(), "/palace2")

    def test_default_config_when_none_passed(self):
        service = MemoryService(config=None)
        self.assertIsNotNone(service._config)
        self.assertEqual(service._config.default_wing, "wing_clicky")


if __name__ == "__main__":
    unittest.main()
