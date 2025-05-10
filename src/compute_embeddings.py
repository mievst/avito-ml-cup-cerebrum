import concurrent.futures
import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

import hydra
import numpy as np
import torch
from hydra.core.config_store import ConfigStore
from PIL import ImageFile
from tqdm import tqdm

from models.img_models import (
    DinoEmbedder,
    EfficientNetEmbedder,
    MobileNetV3Embedder,
    SIGLIP2Embedder,
    ViTEmbedder,
)

EMBEDDERS = {
    'vit': ViTEmbedder,
    'siglip': SIGLIP2Embedder,
    'mobilenet': MobileNetV3Embedder,
    'efficientnet': EfficientNetEmbedder,
    'dino': DinoEmbedder
}


ImageFile.LOAD_TRUNCATED_IMAGES = True
torch.cuda.cache_enabled = False


@dataclass
class ComputeConfig:
    images_dir: str
    output_dir: str
    embedders: List[str]
    batch_size: int = 32
    num_workers: int = 4


cs = ConfigStore.instance()
cs.store(name="compute_config", node=ComputeConfig)


def process_batch(args):
    embedder, image_paths, save_dir = args  # Добавляем save_dir в аргументы
    try:
        embeddings = embedder.get_batch_embeddings(image_paths)
        return [(path, emb) for path, emb in zip(image_paths, embeddings)]
    except Exception as e:
        print(f"Error processing batch: {str(e)}")
        return []


def save_embedding(save_dir: str, img_path: str, embedding: np.ndarray):
    # Создаем имя файла на основе пути к изображению
    img_name = Path(img_path).stem
    emb_path = os.path.join(save_dir, f"{img_name}.npy")
    # Сохраняем эмбеддинг
    np.save(emb_path, embedding)


def get_processed_images(save_dir: str) -> set:
    """Получает список уже обработанных изображений"""
    if not os.path.exists(save_dir):
        return set()

    processed = set()
    for emb_file in Path(save_dir).glob("*.npy"):
        if emb_file.name != "image_paths.npy":  # пропускаем файл со списком путей
            processed.add(emb_file.stem)
    return processed


def compute_image_embeddings(
    images_dir: str,
    output_dir: str,
    embedder_names: List[str],
    batch_size: int = 32,
    num_workers: int = 4
):
    # Создаем выходную директорию
    os.makedirs(output_dir, exist_ok=True)

    # Получаем список всех изображений
    image_paths = []
    valid_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    for ext in valid_extensions:
        image_paths.extend(Path(images_dir).glob(f'**/*{ext}'))
    image_paths = [str(p) for p in image_paths]

    print(f"Found {len(image_paths)} images")

    for embedder_name in embedder_names:
        if embedder_name not in EMBEDDERS:
            print(f"Unknown embedder: {embedder_name}")
            continue

        print(f"\nProcessing with {embedder_name}...")
        embedder = EMBEDDERS[embedder_name](do_rescale=False)

        # Создаем директорию для текущего эмбеддера
        save_dir = os.path.join(output_dir, embedder_name)
        os.makedirs(save_dir, exist_ok=True)

        # Получаем список уже обработанных изображений
        processed_images = get_processed_images(save_dir)

        # Фильтруем только необработанные изображения
        remaining_images = []
        for img_path in image_paths:
            img_name = Path(img_path).stem
            if img_name not in processed_images:
                remaining_images.append(img_path)

        if not remaining_images:
            print(f"All images already processed for {embedder_name}")
            continue

        print(f"Found {len(remaining_images)} images to process "
              f"({len(processed_images)} already processed)")

        # Разбиваем на батчи только необработанные изображения
        batches = [remaining_images[i:i + batch_size]
                   for i in range(0, len(remaining_images), batch_size)]

        processed_paths = []

        # Параллельная обработка батчей
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(process_batch, (embedder, batch, save_dir))
                       for batch in batches]

            for future in tqdm(concurrent.futures.as_completed(futures),
                               total=len(batches)):
                results = future.result()
                for img_path, emb in results:
                    save_embedding(save_dir, img_path, emb)
                    processed_paths.append(img_path)
            embedder.clear_gpu_memory()
            gc.collect()

        embedder.clear_gpu_memory()
        gc.collect()

        # Обновляем список всех обработанных путей
        all_processed_paths = list(processed_images)  # уже существующие
        all_processed_paths.extend(processed_paths)   # новые обработанные

        # Сохраняем обновленный список путей
        paths_array = np.array(all_processed_paths)
        np.save(os.path.join(save_dir, "image_paths.npy"), paths_array)

        print(f"Processed and saved {len(processed_paths)} new embeddings "
              f"(total: {len(all_processed_paths)}) for {embedder_name}")
        del embedder
        torch.cuda.empty_cache()
        gc.collect()


@hydra.main(version_base=None, config_path="conf", config_name="compute_image_embeddings")
def main(cfg: ComputeConfig) -> None:
    # Получаем абсолютные пути, так как Hydra меняет рабочую директорию
    images_dir = hydra.utils.to_absolute_path(cfg.images_dir)
    output_dir = hydra.utils.to_absolute_path(cfg.output_dir)

    compute_image_embeddings(
        images_dir=images_dir,
        output_dir=output_dir,
        embedder_names=cfg.embedders,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers
    )


if __name__ == "__main__":
    main()
