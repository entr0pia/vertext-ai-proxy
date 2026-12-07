import pytest
from pydantic import ValidationError
from vertext_ai_proxy.schemas.embeddings import (
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingObject,
    EmbeddingUsage,
)


def test_embedding_request_single_string_valid():
    req = EmbeddingRequest(model="text-embedding-004", input="hello world")
    assert req.model == "text-embedding-004"
    assert req.input == "hello world"
    assert req.dimensions is None


def test_embedding_request_list_valid():
    req = EmbeddingRequest(
        model="google/gemini-embedding-001",
        input=["text 1", "text 2"],
        dimensions=512,
    )
    assert req.model == "google/gemini-embedding-001"
    assert len(req.input) == 2
    assert req.dimensions == 512


def test_embedding_request_empty_string_rejected():
    with pytest.raises(ValidationError):
        EmbeddingRequest(model="text-embedding-004", input="   ")


def test_embedding_request_empty_list_rejected():
    with pytest.raises(ValidationError):
        EmbeddingRequest(model="text-embedding-004", input=[])


def test_embedding_request_batch_limit_rejected():
    with pytest.raises(ValidationError):
        EmbeddingRequest(model="text-embedding-004", input=["text"] * 251)


def test_embedding_response_serialization():
    resp = EmbeddingResponse(
        model="text-embedding-004",
        data=[
            EmbeddingObject(index=0, embedding=[0.1, 0.2, 0.3]),
            EmbeddingObject(index=1, embedding=[0.4, 0.5, 0.6]),
        ],
        usage=EmbeddingUsage(prompt_tokens=10, total_tokens=10),
    )
    dumped = resp.model_dump()
    assert dumped["object"] == "list"
    assert len(dumped["data"]) == 2
    assert dumped["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    assert dumped["usage"]["total_tokens"] == 10


def test_embedding_request_encoding_format_validation():
    req_default = EmbeddingRequest(model="text-embedding-004", input="hello")
    assert req_default.encoding_format == "float"

    req_base64 = EmbeddingRequest(
        model="gemini-embedding-2",
        input="hello",
        encoding_format="base64",
    )
    assert req_base64.encoding_format == "base64"

    with pytest.raises(ValidationError):
        EmbeddingRequest(
            model="text-embedding-004",
            input="hello",
            encoding_format="int8",
        )


def test_embedding_response_base64_serialization():
    resp = EmbeddingResponse(
        model="gemini-embedding-2",
        data=[
            EmbeddingObject(index=0, embedding="zczMPc3MTD7NzMw+"),
        ],
        usage=EmbeddingUsage(prompt_tokens=4, total_tokens=4),
    )
    dumped = resp.model_dump()
    assert dumped["data"][0]["embedding"] == "zczMPc3MTD7NzMw+"
