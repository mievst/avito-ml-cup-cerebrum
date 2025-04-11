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


class ViTEmbedder:
    def __init__(self, model_name: str = "google/vit-base-patch16-224") -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.feature_extractor = ViTFeatureExtractor.from_pretrained(
            model_name)
        self.model = ViTModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_embedding(self, image_path: str) -> np.ndarray:
        """
        Получает эмбеддинги изображения используя ViT
        Args:
            image_path: путь к изображению
        Returns:
            numpy array с эмбеддингами
        """
        image = Image.open(image_path)
        inputs = self.feature_extractor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0].cpu().numpy()

        return embeddings[0]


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


class SIGLIP2Embedder:
    def __init__(self, model_name: str = "google/siglip2-base-patch16-224") -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.processor = AutoProcessor.from_pretrained(
            model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_image_embedding(self, image_path: str) -> np.ndarray:
        """
        Получает эмбеддинги изображения используя SIGLIP2
        Args:
            image_path: путь к изображению
        Returns:
            numpy array с эмбеддингами
        """
        image = Image.open(image_path)
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            image_features = self.model.get_image_features(**inputs)
            embeddings = image_features.cpu().numpy()

        return embeddings[0]

    def get_text_embedding(self, text: str) -> np.ndarray:
        # Извлекаем заголовок и описание
        title_match = re.search(r'\[TITLE\](.*?)\[/TITLE\]', text)
        desc_match = re.search(r'\[DESC\](.*?)\[/DESC\]', text)

        title = title_match.group(1).strip() if title_match else ""
        desc = desc_match.group(1).strip() if desc_match else ""

        # Берем только первые N слов описания
        desc_words = desc.split()[:30]  # например, первые 30 слов
        short_desc = ' '.join(desc_words)

        # Объединяем заголовок и сокращенное описание
        processed_text = f"{title}. {short_desc}"

        inputs = self.processor(
            text=processed_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            embeddings = text_features.cpu().numpy()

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
            numpy array с эмбеддингами
        """
        # Для T5 используем усреднение последнего скрытого состояния всех токенов
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Используем среднее значение по всем токенам последнего слоя
            embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()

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
