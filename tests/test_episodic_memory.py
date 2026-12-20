"""情景记忆读取与整合的回归测试。"""

from datetime import datetime
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from hello_agents.memory.base import MemoryConfig, MemoryItem
from hello_agents.memory.manager import MemoryManager
from hello_agents.memory.storage.qdrant_store import QdrantConnectionManager
from hello_agents.memory.types import episodic


class TestEpisodicMemory(TestCase):
    def setUp(self):
        storage = TemporaryDirectory()
        self.addCleanup(storage.cleanup)
        with (
            patch.object(episodic, "get_text_embedder"),
            patch.object(episodic, "get_dimension", return_value=384),
            patch.object(QdrantConnectionManager, "get_instance"),
        ):
            self.manager = MemoryManager(
                config=MemoryConfig(storage_path=storage.name),
                enable_working=False,
                enable_semantic=False,
            )
        self.memory = self.manager.memory_types["episodic"]
        self.addCleanup(self.memory.doc_store.close)
        self.item = MemoryItem(
            id="episode-1",
            content="测试情景记忆",
            memory_type="episodic",
            user_id="demo_user",
            timestamp=datetime.now(),
            importance=0.8,
            metadata={
                "session_id": "session-1",
                "context": {"chapter": "8.2"},
                "outcome": "completed",
            },
        )
        self.memory.add(self.item)

    def test_get_all_preserves_episode_fields(self):
        self.assertEqual(self.memory.get_all(), [self.item])

    def test_consolidate_preserves_metadata_and_removes_source(self):
        semantic = Mock()
        self.manager.memory_types["semantic"] = semantic

        count = self.manager.consolidate_memories(
            from_type="episodic", to_type="semantic", importance_threshold=0.8
        )

        self.assertEqual(count, 1)
        self.assertEqual(self.memory.get_all(), [])
        semantic.add.assert_called_once()
        transferred = semantic.add.call_args.args[0]
        self.assertEqual(transferred.id, self.item.id)
        self.assertEqual(transferred.memory_type, "semantic")
        self.assertEqual(transferred.metadata, self.item.metadata)
