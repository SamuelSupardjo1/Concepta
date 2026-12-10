import os
from huggingface_hub import try_to_load_from_cache
from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "intfloat/multilingual-e5-small"


class EmbeddingModel:
    """
    Wrapper untuk model embedding HuggingFace dengan offline cache.
    """

    def __init__(self):
        # Offline once the model is cached; on a fresh machine the first run downloads it.
        cached = isinstance(try_to_load_from_cache(MODEL_NAME, "config.json"), str)
        if cached:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.model = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": "cpu", "local_files_only": cached},
            encode_kwargs={"normalize_embeddings": True},
        )

    def get_model(self):
        return self.model
