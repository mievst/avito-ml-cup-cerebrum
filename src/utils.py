import glob
import logging
import os

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def cosine_similarity_with_temperature(v1: np.ndarray, v2: np.ndarray, temperature: float = 1.0) -> float:
    """
    Вычисляет косинусное сходство с температурным масштабированием

    Args:
        v1, v2: входные вектора
        temperature: параметр температуры (>0).
            Меньшие значения увеличивают контрастность сходства
    Returns:
        Масштабированное косинусное сходство
    """
    cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return cos_sim / temperature


def similarity_metrics(v1: np.ndarray, v2: np.ndarray) -> dict:
    """
    Вычисляет различные метрики сходства между векторами
    """
    # Евклидово расстояние
    l2_dist = np.linalg.norm(v1 - v2)

    # Косинусное сходство
    cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    # Манхэттенское расстояние
    l1_dist = np.sum(np.abs(v1 - v2))

    return {
        "euclidean": l2_dist,
        "cosine": cos_sim,
        "manhattan": l1_dist
    }


def load_random_samples_stream(dataset_type: str, n_samples: int, directory: str = './data/tables',
                               check_images: bool = True, image_folder: str = './data/images/train/valid_images',
                               balanced: bool = True) -> pd.DataFrame:
    """
    Потоковая выборка записей из parquet файлов с одновременной фильтрацией по наличию изображений
    и балансировкой (если требуется), с целью получения ровно n_samples записей.

    Параметры:
    - dataset_type: 'train' или 'test'
    - n_samples: общее количество записей для выборки
    - directory: директория с parquet файлами
    - check_images: если True, записи отбираются только если изображения существуют
    - image_folder: папка, где ищутся изображения
    - balanced: если True, производится одновременный отбор для is_double==1 и is_double==0

    :return: DataFrame с выбранными записями
    """
    pattern = os.path.join(directory, f"{dataset_type}_part_*.snappy.parquet")
    files = glob.glob(pattern)

    if not files:
        logger.error(f"Файлы с шаблоном {pattern} не найдены.")
        raise ValueError(f"Файлы с шаблоном {pattern} не найдены.")
    else:
        logger.info(f"Найдено {len(files)} файлов с шаблоном {pattern}.")

    # Если нужно проверять наличие изображений, подготавливаем список
    if check_images:
        logger.info(f"Проверка наличия изображений в папке: {image_folder}.")
        try:
            image_files = set(os.listdir(image_folder))
        except Exception as e:
            logger.error(f"Ошибка при доступе к папке с изображениями: {e}")
            raise e

        def image_exists(image_name):
            return pd.notna(image_name) and f"{image_name}.jpg" in image_files
    else:
        # Если проверка отключена, то всегда True
        def image_exists(image_name):
            return True

    if balanced:
        samples_per_class = n_samples // 2
        reservoir_dup = []
        reservoir_nondup = []
        count_dup = 0
        count_nondup = 0

        for file in files:
            logger.info(f"Обработка файла: {file}.")
            dataset = ds.dataset(file, format="parquet")
            for batch in dataset.to_batches():
                df_batch = batch.to_pandas()
                for _, row in df_batch.iterrows():
                    # Если включена проверка изображений – фильтруем запись
                    if check_images and not (image_exists(row['base_title_image']) and image_exists(row['cand_title_image'])):
                        continue

                    # Разделяем по классу
                    if row['is_double'] == 1:
                        count_dup += 1
                        if len(reservoir_dup) < samples_per_class:
                            reservoir_dup.append(row.to_dict())
                        else:
                            r = np.random.randint(0, count_dup)
                            if r < samples_per_class:
                                reservoir_dup[r] = row.to_dict()
                    elif row['is_double'] == 0:
                        count_nondup += 1
                        if len(reservoir_nondup) < samples_per_class:
                            reservoir_nondup.append(row.to_dict())
                        else:
                            r = np.random.randint(0, count_nondup)
                            if r < samples_per_class:
                                reservoir_nondup[r] = row.to_dict()
                    else:
                        # Если значение is_double не 0 или 1 – пропускаем
                        continue

        logger.info(
            f"Найдено подходящих записей: is_double==1: {count_dup}, is_double==0: {count_nondup}.")

        if len(reservoir_dup) < samples_per_class or len(reservoir_nondup) < samples_per_class:
            logger.error(
                "Не удалось собрать достаточное количество записей для сбалансированной выборки.")
            raise ValueError(
                "Не удалось собрать достаточное количество записей для сбалансированной выборки.")

        final_samples = reservoir_dup + reservoir_nondup
        logger.info(
            f"Сформирована сбалансированная выборка из {len(final_samples)} записей.")
    else:
        reservoir = []
        count = 0
        for file in files:
            logger.info(f"Обработка файла: {file}.")
            dataset = ds.dataset(file, format="parquet")
            for batch in dataset.to_batches():
                df_batch = batch.to_pandas()
                for _, row in df_batch.iterrows():
                    if check_images and not (image_exists(row['base_title_image']) and image_exists(row['cand_title_image'])):
                        continue
                    count += 1
                    if len(reservoir) < n_samples:
                        reservoir.append(row.to_dict())
                    else:
                        r = np.random.randint(0, count)
                        if r < n_samples:
                            reservoir[r] = row.to_dict()

        if len(reservoir) < n_samples:
            logger.error(
                f"Запрошено {n_samples} записей, но доступно только {len(reservoir)} подходящих записей.")
            raise ValueError(
                f"Запрошено {n_samples} записей, но доступно только {len(reservoir)} подходящих записей.")

        final_samples = reservoir
        logger.info(f"Сформирована выборка из {len(final_samples)} записей.")

    df = pd.DataFrame(final_samples)
    return df
