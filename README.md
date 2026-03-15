# Embed Gen

A library for generating embeddings from various providers.

## Supported Providers
- **LMStudio**: Use with a local LMStudio server.

## Usage

```python
from embed_gen.generator import generate_embeddings

embeddings = generate_embeddings(
    texts=["Hello, world!"],
    model_name="text-embedding-embeddinggemma-300m",
    provider="LMStudio",
    base_url="http://localhost:1234"
)
```
