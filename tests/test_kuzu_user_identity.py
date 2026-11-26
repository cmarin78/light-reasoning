"""Unit tests for KùzuDB UserIdentity nodes and RECOGNIZED_IN relations."""

from pathlib import Path
import pytest

from storage.kuzu_graph import KuzuGraphEngine


@pytest.fixture
def temp_kuzu(tmp_path: Path) -> KuzuGraphEngine:
    """Fixture providing a fresh isolated KùzuDB database in a temp directory."""
    db_path = str(tmp_path / "kuzu_test_user")
    return KuzuGraphEngine(db_path=db_path)


def test_upsert_and_get_user_identity(temp_kuzu: KuzuGraphEngine) -> None:
    """Verify creating and updating UserIdentity nodes."""
    user_id = "user_carlos_01"
    name = "Carlos Marin"
    metadata = {"preferences": {"theme": "dark", "voice": "em_alex"}}

    temp_kuzu.upsert_user_identity(user_id=user_id, name=name, metadata=metadata)

    user = temp_kuzu.get_user_identity(user_id)
    assert user is not None
    assert user["id"] == user_id
    assert user["name"] == name
    assert user["interaction_count"] == 1
    assert user["metadata"]["preferences"]["voice"] == "em_alex"

    # Second interaction increments count
    temp_kuzu.upsert_user_identity(user_id=user_id, name="Carlos M.", metadata=metadata)
    updated = temp_kuzu.get_user_identity(user_id)
    assert updated is not None
    assert updated["name"] == "Carlos M."
    assert updated["interaction_count"] == 2


def test_record_user_recognition_and_list(temp_kuzu: KuzuGraphEngine) -> None:
    """Verify recording recognition events and listing users."""
    temp_kuzu.upsert_universe("univ-default", name="Default", active_branch="main", metadata={})

    temp_kuzu.upsert_user_identity("user_alice", name="Alice")
    temp_kuzu.upsert_user_identity("user_bob", name="Bob")

    temp_kuzu.record_user_recognition("user_alice", "univ-default")

    users = temp_kuzu.list_user_identities()
    assert len(users) == 2
    names = [u["name"] for u in users]
    assert "Alice" in names
    assert "Bob" in names
