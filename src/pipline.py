import logging
import os

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

# Импортируем классы для извлечения признаков
from src.models.img_models import (
    DinoEmbedder,
    EfficientNetEmbedder,
    MobileNetV3Embedder,
    SIGLIP2Embedder,
    ViTEmbedder,
)
from src.utils import load_random_samples_stream

IMAGE_FEATURE_EXTRACTORS = {
    'ViTEmbedder': ViTEmbedder,
    'SIGLIP2Embedder': SIGLIP2Embedder,
    'MobileNetV3Embedder': MobileNetV3Embedder,
    'EfficientNetEmbedder': EfficientNetEmbedder,
    'DinoEmbedder': DinoEmbedder
}

# Настройка логгирования
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_features(image_path: str, extractors: list) -> np.ndarray:
    features = []
    for extractor in extractors:
        emb = extractor.get_image_embedding(image_path)
        features.append(emb)
    # Объединяем признаки по горизонтали
    return np.hstack(features)


@hydra.main(version_base=None, config_path="conf", config_name="pipline")
def main(cfg: DictConfig) -> None:
    logger.info("Старт конвейера обработки с конфигурацией: %s", cfg)
    extractor_names = cfg.get("image_feature_extractors", [])
    logger.info("Используемые экстракторы: %s", extractor_names)

    # Инициализируем экстракторы по конфига
    extractors = [IMAGE_FEATURE_EXTRACTORS[name]()
                  for name in extractor_names if name in IMAGE_FEATURE_EXTRACTORS]

    logger.info("Загрузка обучающих выборок")
    train_df = load_random_samples_stream(
        dataset_type="train", n_samples=cfg.n_samples, directory=cfg.data_dir, image_folder=cfg.img_dir)

    logger.info("Извлечение признаков для base_image")
    train_df['base_image_embedding'] = train_df['base_title_image'].apply(
        lambda x: extract_features(os.path.join(cfg.img_dir, f"{x}.jpg"), extractors))

    logger.info("Извлечение признаков для cand_image")
    train_df['cand_image_embedding'] = train_df['cand_title_image'].apply(
        lambda x: extract_features(os.path.join(cfg.img_dir, f"{x}.jpg"), extractors))

    train_df_y = train_df.pop('is_double')

    # Объединяем эмбеддинги из двух колонок в один вектор
    logger.info("Объединение признаков")
    train_df['combined_embedding'] = train_df.apply(
        lambda row: np.hstack([row['base_image_embedding'], row['cand_image_embedding']]),
        axis=1
    )
    X = np.vstack(train_df['combined_embedding'].values)

    logger.info("Разделение данных на обучающую и тестовую выборки")
    X_train, X_test, y_train, y_test = train_test_split(
        X, train_df_y, test_size=0.2, random_state=42)

    logger.info("Обучение RandomForestClassifier")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    pres = average_precision_score(y_test, y_pred)
    print("Average Precision: ", pres)


if __name__ == '__main__':
    main()
