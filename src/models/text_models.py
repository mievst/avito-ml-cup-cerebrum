import re

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    ViTFeatureExtractor,
    ViTModel,
)


class BERTEmbedder:
    def __init__(self, model_name: str = "ai-forever/sbert_large_nlu_ru") -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Получает эмбеддинги текста используя RuBERT
        Args:
            text: входной текст
        Returns:
            numpy array с эмбеддингами
        """
        inputs = self.tokenizer(text, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0].cpu(
            ).numpy()

        return embeddings[0]


class MultilingualT5Embedder:
    def __init__(self, model_name: str = "google/mt5-base") -> None:
        """
        Инициализирует эмбеддер на основе многоязычной модели T5
        Args:
            model_name: название модели, например 'google/mt5-base'
        """
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Получает эмбеддинги текста используя многоязычную модель T5
        Args:
            text: входной текст
        Returns:
            numpy array с

        """
        # Токенизируем входной текст
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        # Добавляем decoder_input_ids
        decoder_input_ids = self.tokenizer(
            "",  # пустая строка для декодера
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).input_ids

        # Переносим все тензоры на нужное устройство
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        decoder_input_ids = decoder_input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(
                **inputs,
                decoder_input_ids=decoder_input_ids
            )
            # Используем среднее значение по всем токенам последнего слоя
            embeddings = outputs.encoder_last_hidden_state.mean(
                dim=1).cpu().numpy()

        return embeddings[0]


class JinaEmbedder:
    def __init__(self, model_name: str = "jinaai/jina-embeddings-v3") -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.model = SentenceTransformer(
            model_name, trust_remote_code=True, model_kwargs={'default_task': 'classification'})
        self.model.to(self.device)
        self.model.eval()

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Получает эмбеддинги текста используя Jina
        Args:
            text: входной текст
        Returns:
            numpy array с эмбеддингами
        """
        return self.model.encode(text).cpu().numpy()
