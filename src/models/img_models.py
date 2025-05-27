import re
from typing import List, Optional, Union
from urllib.request import urlopen

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import IncrementalPCA
from torchvision import transforms
from transformers import (
    AutoModel,
    AutoProcessor,
    EfficientNetImageProcessor,
    EfficientNetModel,
    ViTImageProcessor,
    ViTModel,
)


class BaseEmbedder:
    def __init__(self, do_rescale: bool = True):
        self.name = "base"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.do_rescale = do_rescale
        self.batch_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor() if do_rescale else transforms.PILToTensor(),
            transforms.Lambda(lambda x: x.half())
        ])

    def preprocess_images(self, image_paths: Union[str, List[str]]) -> torch.Tensor:
        if isinstance(image_paths, str):
            image_paths = [image_paths]

        images = []
        for path in image_paths:
            image = Image.open(path).convert('RGB')
            images.append(self.batch_transform(image))

        return torch.stack(images).to(self.device)

    def get_batch_embeddings(self, image_paths: List[str], batch_size: int = 32) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = self.preprocess_images(batch_paths)
            with torch.no_grad(), torch.amp.autocast(self.device.type, enabled=True):
                embeddings = self._get_embeddings_from_batch(batch_images)
            all_embeddings.append(embeddings)

        return np.concatenate(all_embeddings)

    def clear_gpu_memory(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def get_embeddings_shape(self):
        raise NotImplementedError(
            "This method should be overridden in subclasses.")

    def _get_embeddings_from_batch(self, batch_images: torch.Tensor) -> np.ndarray:
        """
        Метод для получения эмбеддингов из батча изображений.
        Должен быть переопределен в подклассах.
        """
        raise NotImplementedError(
            "This method should be overridden in subclasses.")


class ViTEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "google/vit-base-patch16-224", do_rescale: bool = True) -> None:
        super().__init__(do_rescale=do_rescale)
        self.name = "vit"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.feature_extractor = ViTImageProcessor.from_pretrained(
            model_name, do_rescale=do_rescale)
        self.model = ViTModel.from_pretrained(model_name)
        if self.device.type == "cuda":
            self.model = self.model.half()  # переход на FP16
        else:
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.model = self.model.to(self.device)
        # Включаем выдачу скрытых состояний для возможности извлечения эмбеддингов с разных слоёв
        self.model.config.output_hidden_states = True
        self.model.eval()

    def get_image_embedding(self, image_path: str) -> np.ndarray:
        """
        Получает эмбеддинг изображения используя ViT, CLS токен последнего слоя.
        """
        image = Image.open(image_path).convert("RGB")
        inputs = self.feature_extractor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0].cpu().numpy()

        return embeddings[0]

    def _get_embeddings_from_batch(self, batch_images: torch.Tensor) -> np.ndarray:
        inputs = self.feature_extractor(
            images=batch_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        embeddings = outputs.last_hidden_state[:, 0].cpu().numpy()
        return embeddings

    def get_embeddings_shape(self):
        return (self.model.config.hidden_size,)


class SIGLIP2Embedder(BaseEmbedder):
    def __init__(self, model_name: str = "google/siglip2-base-patch16-224", do_rescale: bool = True) -> None:
        super().__init__(do_rescale=do_rescale)
        self.name = "siglip"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.processor = AutoProcessor.from_pretrained(
            model_name, use_fast=True, do_rescale=do_rescale)
        self.model = AutoModel.from_pretrained(
            model_name,
            output_hidden_states=True
        )
        if self.device.type == "cuda":
            self.model = self.model.half()
        else:
            self.model = torch.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.model = self.model.to(self.device)
        self.model.eval()

    def get_image_embedding(self, image_path: str, normalize: bool = False) -> np.ndarray:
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
            embeddings = image_features.cpu()
            if normalize:
                embeddings = F.normalize(embeddings, p=2, dim=-1)
            embeddings = embeddings.numpy()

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

    def _get_embeddings_from_batch(self, batch_images: torch.Tensor) -> np.ndarray:
        inputs = self.processor(images=batch_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        image_features = self.model.get_image_features(**inputs)
        embeddings = image_features.cpu()
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        return embeddings.numpy()

    def get_embeddings_shape(self):
        return (self.model.config.vision_config.hidden_size,)


class MobileNetV3Embedder(BaseEmbedder):
    def __init__(self, do_rescale: bool = True) -> None:
        super().__init__(do_rescale=do_rescale)
        self.name = "mobilenet"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.model = timm.create_model(
            'mobilenetv3_small_100.lamb_in1k',
            pretrained=True,
            num_classes=0,  # remove classifier nn.Linear
        )
        self.model = self.model.eval().to(self.device)
        data_config = timm.data.resolve_model_data_config(self.model)
        self.transforms = timm.data.create_transform(
            **data_config, is_training=False)
        if not do_rescale:
            # Modify transforms to avoid rescaling
            self.transforms.transforms = [
                t for t in self.transforms.transforms if not isinstance(t, transforms.Normalize)]

    def get_image_embedding(self, image_path: str) -> np.ndarray:
        """
            Получает эмбеддинги изображения используя MobileNetV3
            Args:
                    image_path: путь к изображению
            Returns:
                    numpy array с эмбеддингами
            """
        image = Image.open(image_path).convert("RGB")
        with torch.no_grad():
            output = self.model(self.transforms(
                image).unsqueeze(0).to(self.device))
        return output.cpu().numpy().flatten()

    def _get_embeddings_from_batch(self, batch_images: torch.Tensor) -> np.ndarray:
        output = self.model(batch_images)
        return output.cpu().numpy()

    def get_embeddings_shape(self):
        return (self.model)


class EfficientNetEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "google/efficientnet-b7", use_fp16: bool = False, do_rescale: bool = True) -> None:
        super().__init__(do_rescale=do_rescale)
        self.name = "efficientnet"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.processor = EfficientNetImageProcessor.from_pretrained(
            model_name, do_rescale=do_rescale)
        self.model = EfficientNetModel.from_pretrained(
            model_name).to(self.device)
        if use_fp16 and self.device.type == "cuda":
            self.model.half()  # переводим модель в fp16
        self.model.eval()

    def get_image_embedding(self, image_path: str) -> np.ndarray:
        """
        Получает эмбеддинги изображения используя EfficientNet с глобальным средним пуллингом
        Args:
            image_path: путь к изображению
        Returns:
            numpy array с эмбеддингами
        """
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: (v.to(self.device).half() if self.device.type == "cuda" else v.to(self.device))
                  for k, v in inputs.items()}

        with torch.no_grad():
            output = self.model(**inputs)
            # Предполагаем, что last_hidden_state имеет форму (batch, seq_len, hidden_dim)
            features = output.last_hidden_state  # (1, seq_len, hidden_dim)
            # Применяем global average pooling по измерению seq_len
            pooled_features = features.mean(dim=1)
            # Применяем L2-нормализацию эмбеддингов
            normalized = F.normalize(pooled_features, p=2, dim=-1)
            embeddings = normalized.cpu().numpy()

        return embeddings[0]

    def _get_embeddings_from_batch(self, batch_images: torch.Tensor) -> np.ndarray:
        inputs = self.processor(images=batch_images, return_tensors="pt")
        inputs = {k: (v.to(self.device).half() if self.device.type == "cuda" else v.to(self.device))
                  for k, v in inputs.items()}

        output = self.model(**inputs)
        features = output.last_hidden_state
        pooled_features = features.mean(dim=1)
        normalized = F.normalize(pooled_features, p=2, dim=-1)
        return normalized.cpu().numpy()

    def get_embeddings_shape(self):
        return (self.model.config.output_hidden_states[0].shape[2], )


class DinoEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "facebook/dinov2-base", use_fp16=False, do_rescale: bool = True) -> None:
        super().__init__(do_rescale=do_rescale)
        self.name = "dino"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.processor = ViTImageProcessor.from_pretrained(
            model_name, do_rescale=do_rescale)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        if use_fp16 and self.device.type == "cuda":
            self.model.half()
        self.model.eval()

    def get_image_embedding(self, image_path):
        """
        Получает эмбеддинги изображения используя DINO с глобальным средним пуллингом
        Args:
            image_path (str): путь к изображению
        Returns:
            numpy array с эмбеддингами
        """
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt", size={
                                "height": 224, "width": 224})
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output = self.model(**inputs)
            # Используем pooler_output, так как он содержит эмбеддинги для изображения
            pooled_features = output.pooler_output
        return pooled_features.cpu().numpy()

    def _get_embeddings_from_batch(self, batch_images: torch.Tensor) -> np.ndarray:
        inputs = self.processor(images=batch_images, return_tensors="pt", size={
            "height": 224, "width": 224})
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        output = self.model(**inputs)
        return output.pooler_output.cpu().numpy()

    def get_embeddings_shape(self):
        return (1, self.model.config.hidden_size)
