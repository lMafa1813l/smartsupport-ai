"""Populate the FastEmbed cache and verify inference with a fresh offline model."""

from math import isfinite

from smartsupport.adapters.embedders import FastEmbedEmbedder
from smartsupport.config import Settings


def probe(settings: Settings) -> int:
    """Force lazy ONNX initialization and check the resulting vector."""
    (vector,) = FastEmbedEmbedder(settings).embed(["No puedo iniciar sesión"])
    if not vector or not all(map(isfinite, vector)):
        raise ValueError("Invalid embedding")
    return len(vector)


def main() -> None:
    """Fail the build if the cached model cannot be reloaded offline."""
    settings = Settings()
    print(f"FastEmbed: {settings.embedding_model}", flush=True)
    dimension = probe(settings)
    try:
        offline = settings.model_copy(update={"fastembed_local_files_only": True})
        if probe(offline) != dimension:
            raise ValueError("Embedding dimension changed")
    except Exception as exc:
        raise SystemExit(f"FastEmbed offline reload failed (local_files_only=True): {exc}") from exc
    print(f"Offline reload OK (local_files_only=True, dim={dimension})")


if __name__ == "__main__":
    main()
