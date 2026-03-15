import httpx
from typing import List

def generate_embeddings(texts: List[str], model_name: str, provider: str, base_url: str) -> List[List[float]]:
    """Get embeddings from the configured provider.

    Args:
        texts: List of texts to embed.
        model_name: Name of the model to use.
        provider: Provider name (e.g., 'LMStudio').
        base_url: Base URL for the provider's API.

    Returns:
        List of embedding vectors.
    """
    if provider.lower() == "lmstudio":
        response = httpx.post(
            f"{base_url}/v1/embeddings",
            json={
                "model": model_name,
                "input": texts,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return [item["embedding"] for item in data["data"]]
    else:
        raise NotImplementedError(f"Provider {provider} not implemented.")
