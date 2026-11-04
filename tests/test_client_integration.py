"""Application-managed SDK credentials flow through the framework adapter."""

import httpx
import pytest
from llama_index.core.vector_stores.types import VectorStoreQuery
from originchain import Client, OCAuthError

from llama_index.vector_stores.originchain import OriginChainVectorStore


def test_rotating_credentials_preserve_auth_error_and_client_ownership():
    tokens = iter(["expired", "current", "still-owned"])
    requests, events = [], []

    def handle(request):
        requests.append(request.headers["Authorization"])
        if len(requests) == 1:
            return httpx.Response(401, json={"code": "token_expired"})
        return httpx.Response(200, json=[])

    with Client(
        url="https://fixture.invalid/opaque/db",
        token_provider=lambda: next(tokens),
        transport=httpx.MockTransport(handle),
        on_request=events.append,
    ) as client:
        store = OriginChainVectorStore(client=client, table="docs", dim=2)
        with pytest.raises(OCAuthError):
            store.query(VectorStoreQuery(query_embedding=[1.0, 0.0]))
        assert requests == ["Bearer expired"]
        store.query(VectorStoreQuery(query_embedding=[1.0, 0.0]))
        # The application can continue using its own SDK client after store calls.
        client.vector_topk("docs", query=[1.0, 0.0], dim=2, k=1)
    assert requests == ["Bearer expired", "Bearer current", "Bearer still-owned"]
    assert [event.error_kind for event in events] == ["authentication", None, None]
    assert all(event.operation == "vector" for event in events)
    assert "current" not in repr(events)
