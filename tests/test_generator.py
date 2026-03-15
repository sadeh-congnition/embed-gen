import pytest
import httpx
from embed_gen.generator import generate_embeddings

def test_generate_embeddings_lmstudio(mocker):
    # Mock httpx.post
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {"embedding": [0.1, 0.2, 0.3]}
        ]
    }
    mocker.patch("httpx.post", return_value=mock_response)

    texts = ["test text"]
    model_name = "test-model"
    provider = "LMStudio"
    base_url = "http://localhost:1234"

    embeddings = generate_embeddings(texts, model_name, provider, base_url)

    assert embeddings == [[0.1, 0.2, 0.3]]
    httpx.post.assert_called_once_with(
        "http://localhost:1234/v1/embeddings",
        json={
            "model": "test-model",
            "input": ["test text"],
        },
        timeout=120.0,
    )

def test_generate_embeddings_unsupported_provider():
    with pytest.raises(NotImplementedError, match="Provider Unsupported not implemented."):
        generate_embeddings(["test"], "model", "Unsupported", "url")
