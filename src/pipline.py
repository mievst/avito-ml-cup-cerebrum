import logging
import os

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from scipy.spatial.distance import cosine
import gc
import torch
from PIL import ImageFile
import sklearn
import pandas as pd

# Импортируем классы для извлечения признаков
from src.models.img_models import (
    DinoEmbedder,
    EfficientNetEmbedder,
    MobileNetV3Embedder,
    SIGLIP2Embedder,
    ViTEmbedder,
)
from src.utils import load_random_samples_stream, split_dataset, clean_dataset

IMAGE_FEATURE_EXTRACTORS = {
    'vit': ViTEmbedder,
    'siglip': SIGLIP2Embedder,
    'mobilenet': MobileNetV3Embedder,
    'efficientnet': EfficientNetEmbedder,
    'dino': DinoEmbedder
}

# Настройка логгирования
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

ImageFile.LOAD_TRUNCATED_IMAGES = True
sklearn.set_config(transform_output="pandas")


def extract_features(image_path: str, extractors: list) -> np.ndarray:
    features = []
    image_path = os.path.normpath(image_path)
    image_basename = os.path.basename(image_path)
    for extractor in extractors:
        if not os.path.exists(image_path):
            empty_embedding = np.zeros(
                extractor.get_embeddings_shape())
            features.append(empty_embedding)
            continue
        embeddings_path = os.path.join(
            os.path.dirname(image_path),
            "..",
            "embeddings",
            extractor.name,
            f"{image_basename.split('.')[0]}.npy"
        )
        embeddings_path = os.path.normpath(embeddings_path)
        if os.path.exists(embeddings_path):
            features.append(np.load(embeddings_path))
            continue
        try:
            emb = extractor.get_image_embedding(image_path)
            np.save(embeddings_path, emb)
        except Exception as e:
            emb = np.zeros(extractor.get_embeddings_shape())
            print(f"Error extracting features for {image_path}: {str(e)}")
        features.append(emb)
    # Объединяем признаки по горизонтали
    return np.hstack(features)


def train_test_split(df, cfg: DictConfig):
    logger.info("Разделение данных на обучающую и тестовую выборки")
    X_train, X_test = split_dataset(
        df, cfg.train_frac, cfg.gamma, verbose=True)

    X_train = preprocess_df(X_train, cfg)
    X_test = preprocess_df(X_test, cfg)

    y_train = X_train.pop('is_double').values
    y_test = X_test.pop('is_double').values
    return X_train, y_train, X_test, y_test

def predict_test(cfg, model, features=None):
    df = load_random_samples_stream(
        dataset_type="test", n_samples=500_000, directory=cfg.data_dir,
        check_images=False, image_folder=cfg.test_img_dir, balanced=False)
    test_df = preprocess_df(df.copy(), cfg, is_test=True)
    columns = test_df.columns.intersection(features)
    X_test = test_df[columns].copy()
    X_test = X_test.reindex(columns=features)
    probas = model.predict_proba(X_test)
    results = pd.DataFrame({
        'base_id': df['base_item_id'],
        'cand_id': df['cand_item_id'],
        'probability': probas[:, 1]
    })
    results.to_csv("results.csv", index=False)

def preprocess_df(df, cfg: DictConfig, is_test=False):
    extractor_names = cfg.get("image_feature_extractors", [])
    logger.info("Используемые экстракторы: %s", extractor_names)
    # Инициализируем экстракторы по конфигу
    extractors = [IMAGE_FEATURE_EXTRACTORS[name]()
                for name in extractor_names if name in IMAGE_FEATURE_EXTRACTORS]

    logger.info("Извлечение признаков для base_image")
    if is_test:
        img_dir = cfg.test_img_dir
    else:
        img_dir = cfg.train_img_dir
    base_img_embeddings = df['base_title_image'].apply(
        lambda x: extract_features(os.path.join(img_dir, f"{x}.jpg"), extractors))

    logger.info("Извлечение признаков для cand_image")
    cand_img_embeddings = df['cand_title_image'].apply(
        lambda x: extract_features(os.path.join(img_dir, f"{x}.jpg"), extractors))

    img_distances = np.array([
        cosine(base_emb, cand_emb)
        for base_emb, cand_emb in zip(base_img_embeddings, cand_img_embeddings)
    ])
    df['img_embedding_distance'] = img_distances
    df['img_embedding_distance'] = df['img_embedding_distance'].astype('float32')

    del extractors
    gc.collect()
    torch.cuda.empty_cache()

    df = clean_dataset(df, is_test=is_test)

    # Обрабатываем категориальные признаки
    categorical_columns = ['category_name', 'subcategory_name']
    flag = True
    i = 1
    while flag:
        if f'base_param{i}' in df.columns and f'cand_param{i}' in df.columns:
            categorical_columns.append(f'param{i}')
        else:
            flag = False
        i += 1
    def params_distances(row):
        counter = 0
        for param in categorical_columns:
            if row[f'base_{param}'] != row[f'cand_{param}']:
                counter += 1
        if not row['is_same_location']:
            counter += 1
        if not row['is_same_region']:
            counter += 1
        return counter / (len(categorical_columns) + 2)
    params_distances = df.apply(params_distances, axis=1)
    df['params_distances'] = params_distances
    df['params_distances'] = df['params_distances'].astype('float32')
    for param in categorical_columns:
        df.drop(columns=f'base_{param}', axis=1, inplace=True)
        df.drop(columns=f'cand_{param}', axis=1, inplace=True)
    return df


@hydra.main(version_base=None, config_path="conf", config_name="pipline")
def main(cfg: DictConfig) -> None:
    logger.info("Старт конвейера обработки с конфигурацией: %s", cfg)
    logger.info("Загрузка обучающих выборок")
    df = load_random_samples_stream(
        dataset_type="train",
        n_samples=cfg.n_samples,
        directory=cfg.data_dir,
        image_folder=cfg.train_img_dir,
        check_images=False,
        balanced=True
    )
    X_train, y_train, X_test, y_test = train_test_split(df, cfg)

    logger.info("Обучение RandomForestClassifier")
    logger.info("Размер обучающей выборки: %s", len(X_train))
    logger.info("Размер тестовой выборки: %s", len(X_test))
    logger.info("Фичи для обучения: %s", X_train.columns)
    clf = RandomForestClassifier(n_estimators=1000, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    pres = average_precision_score(y_test, y_pred)
    features = list(X_train.columns)
    del X_train, y_train, X_test, y_test
    gc.collect()
    print("Average Precision: ", pres)
    predict_test(cfg, clf, features=features)


if __name__ == '__main__':
    main()
