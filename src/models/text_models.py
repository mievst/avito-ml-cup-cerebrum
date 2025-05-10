import gc
import glob
import re
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial.distance import cosine
from sentence_transformers import (
    InputExample,
    SentencesDataset,
    SentenceTransformer,
    evaluation,
    losses,
)
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    ViTFeatureExtractor,
    ViTModel,
)


def preprocess_text_series(series: pd.Series) -> pd.Series:
    return (
        series
        .str.replace(r'\[/?[A-Z]+\]', '', regex=True)
        .str.replace(r'\s+', ' ', regex=True)
        .str.lower()
    )


class BERTEmbedder:
    def __init__(self,
                 model_name: str = "ai-forever/sbert_large_nlu_ru",
                 device: str = None,
                 multi_gpu: bool = False,
                 max_seq_length: int = 256):
        self.devices = self._get_available_devices(device, multi_gpu)
        self.max_seq_length = max_seq_length
        self.models = self._init_models(model_name)
        self.is_multi_gpu = len(self.devices) > 1

    def _get_available_devices(self, device, multi_gpu):
        if device:
            return [torch.device(device)]

        if multi_gpu and torch.cuda.device_count() > 1:
            return [torch.device(f'cuda:{i}')
                    for i in range(torch.cuda.device_count())]

        return [torch.device("cuda" if torch.cuda.is_available() else "cpu")]

    def _init_models(self, model_name):
        models = []
        for device in self.devices:
            model = SentenceTransformer(model_name).to(device)
            model.max_seq_length = self.max_seq_length  # Установка максимальной длины
            models.append(model)
        return models

    def get_text_embedding(
        self,
        texts: List[str],
        batch_size: int = 32,  # Уменьшенный размер батча по умолчанию
        use_amp: bool = True,
        show_progress_bar: bool = True
    ) -> np.ndarray:
        if self.is_multi_gpu:
            return self._encode_multi_gpu(texts, batch_size, use_amp)

        return self.models[0].encode(
            texts,
            batch_size=self._dynamic_batch_size(texts, batch_size),
            convert_to_numpy=True,
            use_amp=use_amp,
            show_progress_bar=show_progress_bar
        )

    def _encode_multi_gpu(self, texts, batch_size, use_amp):
        chunk_size = len(texts) // len(self.devices) + 1
        text_chunks = [texts[i:i+chunk_size]
                       for i in range(0, len(texts), chunk_size)]

        results = []
        for model, chunk in zip(self.models, text_chunks):
            emb = model.encode(
                chunk,
                batch_size=self._dynamic_batch_size(chunk, batch_size),
                convert_to_numpy=True,
                use_amp=use_amp,
                show_progress_bar=True  # Отключаем прогресс-бар для каждого чанка
            )
            results.append(emb)
            torch.cuda.empty_cache()  # Принудительная очистка памяти после каждого чанка

        return np.concatenate(results, axis=0)

    def _dynamic_batch_size(self, texts, base_batch_size):
        avg_length = np.mean([len(t) for t in texts])
        return max(1, int(base_batch_size * (self.max_seq_length / avg_length)))

    def __del__(self):
        if hasattr(self, 'models'):
            del self.models
        torch.cuda.empty_cache()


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
