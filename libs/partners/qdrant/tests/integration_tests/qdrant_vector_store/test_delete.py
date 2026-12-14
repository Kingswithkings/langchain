import pytest

from langchain_qdrant import QdrantVectorStore
from tests.integration_tests.common import ConsistentFakeEmbeddings
from tests.integration_tests.fixtures import qdrant_locations


@pytest.mark.parametrize("location", qdrant_locations())
@pytest.mark.parametrize("ids", [None, []])
def test_delete_without_ids_is_noop(location: str, ids: list[str | int] | None) -> None:
    """`delete()` without ids returns False and keeps all points (#42418)."""
    docsearch = QdrantVectorStore.from_texts(
        ["foo", "bar"],
        ConsistentFakeEmbeddings(),
        location=location,
    )
    assert docsearch.delete(ids) is False
    assert docsearch.client.count(docsearch.collection_name).count == 2


@pytest.mark.parametrize("location", qdrant_locations())
def test_delete_by_ids(location: str) -> None:
    ids = [
        "fa38d572-4c31-4579-aedc-1960d79df6df",
        "cdc1aa36-d6ab-4fb2-8a94-56674fd27484",
    ]
    docsearch = QdrantVectorStore.from_texts(
        ["foo", "bar"],
        ConsistentFakeEmbeddings(),
        ids=ids,
        location=location,
    )
    assert docsearch.delete([ids[0]]) is True
    assert docsearch.client.count(docsearch.collection_name).count == 1
