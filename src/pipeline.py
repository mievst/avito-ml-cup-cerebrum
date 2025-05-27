import logging
import os

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.ensemble import  GradientBoostingClassifier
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
from src.utils import load_random_samples_stream, split_dataset, clean_dataset_and_delete_features, similarity_metrics

IMAGE_FEATURE_EXTRACTORS = {
    'vit': ViTEmbedder,
    'siglip': SIGLIP2Embedder,
    'mobilenet': MobileNetV3Embedder,
    'efficientnet': EfficientNetEmbedder,
    'dino': DinoEmbedder
}

# Настройка логгирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
    )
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
        if os.path.exists(embeddings_path) and os.path.getsize(embeddings_path) > 0:
            emb = np.load(embeddings_path)
            if emb.shape == extractor.get_embeddings_shape():
                features.append(np.load(embeddings_path))
                continue
        try:
            emb = extractor.get_image_embedding(image_path)
            np.save(embeddings_path, emb)
        except Exception as e:
            emb = np.zeros(extractor.get_embeddings_shape())
            print(f"Error extracting features for {image_path}: {str(e)}")
        if emb.shape != extractor.get_embeddings_shape():
            print(f"Warning: shape of embedding for {image_path} is {emb.shape} instead of {extractor.get_embeddings_shape()}")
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
        dataset_type="test",
        n_samples=500_000,
        directory=cfg.data_dir,
        check_images=False,
        image_folder=cfg.test_img_dir,
        balanced=False)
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

    # Проверка и обработка разных размерностей embedding векторов
    img_cosine_distances = []
    img_euclidian_distances = []
    img_manhattan_distances = []
    for base_emb, cand_emb in zip(base_img_embeddings, cand_img_embeddings):
        if base_emb.shape != cand_emb.shape:
            # Если размеры не совпадают, используем общую часть (наименьшее измерение) или другую метрику
            min_shape = min(base_emb.shape[0], cand_emb.shape[0])
            base_truncated = base_emb[:min_shape]
            cand_truncated = cand_emb[:min_shape]
            metrics = similarity_metrics(base_truncated, cand_truncated)
            cosine_distance = metrics['cosine']
            euclidean_distance = metrics['euclidean']
            manhattan_distance = metrics['manhattan']
        else:
            metrics = similarity_metrics(base_emb, cand_emb)
            cosine_distance = metrics['cosine']
            euclidean_distance = metrics['euclidean']
            manhattan_distance = metrics['manhattan']
        img_cosine_distances.append(cosine_distance)
        img_euclidian_distances.append(euclidean_distance)
        img_manhattan_distances.append(manhattan_distance)

    df['img_embedding_distance'] = np.array(img_cosine_distances)
    df['img_embedding_distance'] = df['img_embedding_distance'].astype('float32')
    df['img_embedding_distance'] = df['img_embedding_distance'].fillna(df['img_embedding_distance'].mean())

    df['img_euclidean_distance'] = np.array(img_euclidian_distances)
    df['img_euclidean_distance'] = df['img_euclidean_distance'].astype('float32')
    df['img_euclidean_distance'] = df['img_euclidean_distance'].fillna(df['img_euclidean_distance'].mean())


    df['img_manhattan_distance'] = np.array(img_manhattan_distances)
    df['img_manhattan_distance'] = df['img_manhattan_distance'].astype('float32')
    df['img_manhattan_distance'] = df['img_manhattan_distance'].fillna(df['img_manhattan_distance'].mean())


    del extractors
    gc.collect()
    torch.cuda.empty_cache()

    df = clean_dataset_and_delete_features(df, is_test=is_test)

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
    def params_distances_count(row):
        counter = 0
        for param in categorical_columns:
            if row[f'base_{param}'] != row[f'cand_{param}']:
                counter += 1
        if not row['is_same_location']:
            counter += 1
        if not row['is_same_region']:
            counter += 1
        return counter / (len(categorical_columns) + 2)
    params_distances = df.apply(params_distances_count, axis=1)
    df['params_distances'] = params_distances
    df['params_distances'] = df['params_distances'].astype('float32')
    for param in categorical_columns:
        df.drop(columns=f'base_{param}', axis=1, inplace=True)
        df.drop(columns=f'cand_{param}', axis=1, inplace=True)

    df["price_diff"] = (df["base_price"] - df["cand_price"]).astype('float32')
    df["price_diff"] = df["price_diff"] / df["base_price"].max()
    df["count_images_diff"] = (df["base_count_images"] - df["cand_count_images"]).astype('float32')
    df["count_images_diff"] = df["count_images_diff"] / df["base_count_images"].max()
    df.drop(
        columns=[
            'base_price',
            'cand_price',
            'is_same_location',
            'is_same_region',
            'base_count_images',
            'cand_count_images'
            ],
        axis=1,
        inplace=True)

    df['embedding_distance'] = df['embedding_distance'].fillna(df['embedding_distance'].mean())
    df['tfidf_similarity'] = df['tfidf_similarity'].fillna(df['tfidf_similarity'].mean(),)
    df['cross_score'] = df['cross_score'].fillna(df['cross_score'].mean())
    df['json_embedding_distance'] = df['json_embedding_distance'].fillna(df['json_embedding_distance'].mean())
    df['params_distances'] = df['params_distances'].fillna(df['params_distances'].mean())
    df['price_diff'] = df['price_diff'].fillna(df['price_diff'].mean())
    df['count_images_diff'] = df['count_images_diff'].fillna(df['count_images_diff'].mean())
    return df


@hydra.main(version_base=None, config_path="conf", config_name="pipeline")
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

    logger.info("Обучение GradientBoostingClassifier")
    logger.info("Размер обучающей выборки: %s", len(X_train))
    logger.info("Размер тестовой выборки: %s", len(X_test))
    logger.info("Фичи для обучения: %s", X_train.columns)
    clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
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
