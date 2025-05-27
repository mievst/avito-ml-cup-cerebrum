import logging
import os

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.ensemble import  GradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from scipy.spatial.distance import cosine
import gc
import torch
from PIL import ImageFile
import sklearn
import pandas as pd
import matplotlib.pyplot as plt


# Импортируем классы для извлечения признаков
from src.models.img_models import (
    DinoEmbedder,
    EfficientNetEmbedder,
    MobileNetV3Embedder,
    SIGLIP2Embedder,
    ViTEmbedder,
)
from src.utils import load_random_samples_stream, split_dataset, clean_dataset_and_delete_features, similarity_metrics
from src.table_transform import get_base_transformer
from src.ensemble import (
    EnsembleClassifier,
    EnsembleModel,
    EnsembleDataset,
    SimpleEnsembleDataset
)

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


def train_test_split(df, cfg: DictConfig) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    logger.info("Разделение данных на обучающую и тестовую выборки")
    X_train, X_test = split_dataset(
        df, cfg.train_frac, cfg.gamma, verbose=True)

    table_transformer = get_base_transformer()
    X_train_table = table_transformer.fit_transform(X_train)
    X_test_table = table_transformer.transform(X_test)
    X_train = preprocess_df(X_train, cfg)
    X_test = preprocess_df(X_test, cfg)
    X_train = pd.concat([X_train, X_train_table], axis=1)
    X_test = pd.concat([X_test, X_test_table], axis=1)
    X_train.info()

    y_train = X_train.pop('is_double').values
    y_test = X_test.pop('is_double').values
    return X_train, y_train, X_test, y_test

def predict_test(cfg, model, embedder=None, features=None, result_file="results.csv"):
    df = load_random_samples_stream(
        dataset_type="test",
        n_samples=500_000,
        directory=cfg.data_dir,
        check_images=False,
        image_folder=cfg.test_img_dir,
        balanced=False)
    test_df = preprocess_df(df.copy(), cfg, is_test=True)
    if type(features) is list:
        columns = test_df.columns.intersection(features)
        X_test = test_df[columns].copy()
        X_test = X_test.reindex(columns=features)
    if type(embedder) is EnsembleClassifier:
        X_test = embedder.extract_features(SimpleEnsembleDataset(X_test, np.zeros(len(X_test))))
    if type(model) is EnsembleClassifier:
        X_test = SimpleEnsembleDataset(X_test, np.zeros(len(X_test)))
    probas = model.predict_proba(X_test)
    results = pd.DataFrame({
        'base_id': df['base_item_id'],
        'cand_id': df['cand_item_id'],
        'probability': probas[:, 1]
    })
    results.to_csv(result_file, index=False)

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
    img_embedding_distance = []
    for base_emb, cand_emb in zip(base_img_embeddings, cand_img_embeddings):
        if base_emb.shape != cand_emb.shape:
            # Если размеры не совпадают, используем общую часть (наименьшее измерение) или другую метрику
            min_shape = min(base_emb.shape[0], cand_emb.shape[0])
            base_truncated = base_emb[:min_shape]
            cand_truncated = cand_emb[:min_shape]
            embed_diff = np.abs(base_truncated - cand_truncated)
            metrics = similarity_metrics(base_truncated, cand_truncated)
            cosine_distance = metrics['cosine']
            euclidean_distance = metrics['euclidean']
            manhattan_distance = metrics['manhattan']
        else:
            metrics = similarity_metrics(base_emb, cand_emb)
            cosine_distance = metrics['cosine']
            euclidean_distance = metrics['euclidean']
            manhattan_distance = metrics['manhattan']
            embed_diff = np.abs(base_emb - cand_emb)
        img_cosine_distances.append(cosine_distance)
        img_euclidian_distances.append(euclidean_distance)
        img_manhattan_distances.append(manhattan_distance)
        img_embedding_distance.append(embed_diff)

    df['img_cosine_distances'] = np.array(img_cosine_distances)
    df['img_cosine_distances'] = df['img_cosine_distances'].astype('float32')
    df['img_cosine_distances'] = df['img_cosine_distances'].fillna(df['img_cosine_distances'].mean())

    df['img_euclidean_distance'] = np.array(img_euclidian_distances)
    df['img_euclidean_distance'] = df['img_euclidean_distance'].astype('float32')
    df['img_euclidean_distance'] = df['img_euclidean_distance'].fillna(df['img_euclidean_distance'].mean())


    df['img_manhattan_distance'] = np.array(img_manhattan_distances)
    df['img_manhattan_distance'] = df['img_manhattan_distance'].astype('float32')
    df['img_manhattan_distance'] = df['img_manhattan_distance'].fillna(df['img_manhattan_distance'].mean())

    df['img_embedding_distance'] = img_embedding_distance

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
    df['tfidf_similarity'] = df['tfidf_similarity'].fillna(df['tfidf_similarity'].mean())
    df['cross_score'] = df['cross_score'].fillna(df['cross_score'].mean())
    df['json_embedding_distance'] = df['json_embedding_distance'].fillna(df['json_embedding_distance'].mean())
    df['params_distances'] = df['params_distances'].fillna(df['params_distances'].mean())
    df['price_diff'] = df['price_diff'].fillna(df['price_diff'].mean())
    df['count_images_diff'] = df['count_images_diff'].fillna(df['count_images_diff'].mean())
    return df

def pr_curve(y_true, y_pred, name):
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    f1 = (2 * precision * recall) / (precision + recall)
    plt.plot(recall, precision, label=name)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    plt.show()

@hydra.main(version_base=None, config_path="conf", config_name="pipeline")
def main(cfg: DictConfig) -> None:
    logger.info("Старт конвейера обработки с конфигурацией: %s", cfg)
    logger.info("Загрузка обучающих выборок")

    extractor_names = cfg.get("image_feature_extractors", [])
    logger.info("Используемые экстракторы: %s", extractor_names)
    # Инициализируем экстракторы по конфигу
    extractors = [IMAGE_FEATURE_EXTRACTORS[name]()
                for name in extractor_names if name in IMAGE_FEATURE_EXTRACTORS]

    df = load_random_samples_stream(
        dataset_type="train",
        n_samples=cfg.n_samples,
        directory=cfg.data_dir,
        image_folder=cfg.train_img_dir,
        check_images=False,
        balanced=True
    )
    X_train, y_train, X_test, y_test = train_test_split(df, cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for col in X_train.columns:
        if X_train[col].dtype in ['float32', 'float64']:
            # Проверяем на бесконечные значения
            X_train[col] = X_train[col].replace([np.inf, -np.inf], np.nan)
            X_test[col] = X_test[col].replace([np.inf, -np.inf], np.nan)

            # Заполняем NaN медианными значениями
            median = X_train[col].median()
            X_train[col] = X_train[col].fillna(median)
            X_test[col] = X_test[col].fillna(median)

            # Нормализуем данные
            mean = X_train[col].mean()
            std = X_train[col].std()
            if std != 0:
                X_train[col] = (X_train[col] - mean) / std
                X_test[col] = (X_test[col] - mean) / std

    if X_train.isna().sum().sum() > 0 or X_test.isna().sum().sum() > 0:
        logger.warning("Обнаружены пропуски в данных. Заполнение пропусков...")
        for col in X_train.columns:
            if X_train[col].isna().any():
                if X_train[col].dtype == 'object':
                    # Если столбец категориальный, заполняем самым частым значением
                    mode_value = X_train[col].mode()[0]
                    X_train[col] = X_train[col].fillna(mode_value)
                    X_test[col] = X_test[col].fillna(mode_value)
                if X_train[col].dtype == 'bool':
                    # Если столбец булевый, заполняем False
                    X_train[col] = X_train[col].fillna(False)
                    X_test[col] = X_test[col].fillna(False)
                if X_train[col].dtype in ["int32", "int64"]:
                    # Если столбец целочисленный, заполняем нулями
                    X_train[col] = X_train[col].fillna(0)
                    X_test[col] = X_test[col].fillna(0)

    train_dataset = SimpleEnsembleDataset(X_train, y_train)
    test_dataset = SimpleEnsembleDataset(X_test, y_test)

    trainer = EnsembleClassifier(
        model_cls=EnsembleModel,
        epochs=cfg.epochs,
        cv=cfg.cv,
        device=device,
        model_kwargs={
            'image_input_dim': train_dataset[0][0]["img_head"].shape[0],
            'tabular_input_dim': train_dataset[0][0]["tabular_head"].shape[0],
        },
        mixed_precision=False,
        accumulation_steps=1,
        early_stopping_patience=3,
        scheduler_type=cfg.scheduler_type,
        batch_size=cfg.batch_size,
        lr=cfg.lr
    )

    if cfg.get("saved_model_path", None) is not None:
        logger.info("Загрузка сохраненной модели из %s", cfg.saved_model_path)
        trainer.load_model(cfg.saved_model_path)
    else:
        trainer.fit(train_dataset)

    y_score = trainer.predict_proba(test_dataset)

    best_thresh, best_AP = 0.0, 0.0
    for t in np.linspace(0, 1, 100):
        preds = (y_score[:, 1] > t).astype(int)
        ap = average_precision_score(y_test, preds)
        if ap > best_AP:
            best_thresh, best_AP = t, ap
    y_pred = (y_score[:, 1] > best_thresh).astype(int)
    logger.info("Best threshold: %f, Best AP: %f", best_thresh, best_AP)
    trainer.threshold = best_thresh
    pres = average_precision_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred)
    logger.info("ROC AUC: %f", auc)

    print("Average Precision for ensemble: ", pres)
    logger.info("Сохранение модели в файл ensemble_model.pth")
    trainer.save_model("ensemble_model.pth")
    features = list(X_train.columns)
    predict_test(cfg, trainer, features=features, result_file="ensemble_res.csv")
    gc.collect()
    torch.cuda.empty_cache()

    # Извлекаем признаки из обучающей выборки
    X_train = trainer.extract_features(train_dataset)
    X_test = trainer.extract_features(test_dataset)

    logger.info("Обучение GradientBoostingClassifier")
    clf = GradientBoostingClassifier(n_estimators=1000, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    pres = average_precision_score(y_test, y_pred)
    del X_train, y_train, X_test, y_test
    gc.collect()
    torch.cuda.empty_cache()
    print("Average Precision: ", pres)
    predict_test(cfg, clf, embedder=trainer, features=features, result_file="gb_res.csv")


if __name__ == '__main__':
    main()
