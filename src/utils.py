import glob
import logging
import os
import json
from tqdm import tqdm

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import matplotlib.pyplot as plt
import networkx as nx
import gc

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
                gc.collect()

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
                gc.collect()

        if len(reservoir) < n_samples:
            logger.error(
                f"Запрошено {n_samples} записей, но доступно только {len(reservoir)} подходящих записей.")
            raise ValueError(
                f"Запрошено {n_samples} записей, но доступно только {len(reservoir)} подходящих записей.")

        final_samples = reservoir
        logger.info(f"Сформирована выборка из {len(final_samples)} записей.")

    df = pd.DataFrame(final_samples)
    return df

def split_dataset(df: pd.DataFrame, train_frac: float, gamma: float, verbose: bool=False):
    """
    Divide dataset on train and val subsets.

    Rows of the dataframe can't be divided if:
    - they have the same base_item_id
    - they have the same cand_item_id
    - base_item_id of the first row is equal to cand_item_id of the second row
    - they have the same group_id

    action_date of rows from train subset shall be less than action_date of rows from val subset.

    Fraction of positive is_double in both subset should be the same as in the original set.

    Args:
        df: table to split
        train_frac: desired fraction of rows in train subset
        gamma: parameter from 0 to 1 for division optimization. Larger the parameter more stratified subsets will be
        verbose: is progress shown. Defaults to False
    Returns:
        (train_ids, val_ids) - tuple of indexes of train rows and validation rows
    """

    # 1) making graph with rows as vertices
    if verbose:
        print('adding nodes to the graph:')

    graph = nx.Graph()
    for idx in tqdm(df.index):
        graph.add_node(idx)

    # 2) adding edges according to [base/cand]_item_id
    if verbose:
        print('adding edges on rows with the same base_item_id:')

    group_indexes = df.groupby('base_item_id').indices
    for indexes in (tqdm(group_indexes.values()) if verbose else group_indexes.values):
        for i in range(1, len(indexes)):
            graph.add_edge(indexes[i-1], indexes[i])

    if verbose:
        print('adding edges on rows with the same cand_item_id:')

    group_indexes = df.groupby('cand_item_id').indices
    for indexes in (tqdm(group_indexes.values()) if verbose else group_indexes.values()):
        for i in range(1, len(indexes)):
            graph.add_edge(indexes[i-1], indexes[i])

    if verbose:
        print('adding edges on rows if cand_item_id of the first row is equal to base_item_id of the second row:')

    cand_to_indexes = df.groupby('cand_item_id').indices
    for first_index, row in (tqdm(df.iterrows()) if verbose else group_indexes.values()):
        second_indexes = cand_to_indexes.get(row['base_item_id'], [])
        for second_index in second_indexes:
            graph.add_edge(first_index, second_index)

    # 3) adding edges on rows with the same group_id
    if verbose:
        print('adding edges on rows with the same group_id:')

    group_indexes = df.groupby('group_id').indices
    for indexes in (tqdm(group_indexes.values()) if verbose else group_indexes.values()):
        for i in range(1, len(indexes)):
            graph.add_edge(indexes[i-1], indexes[i])

    # 4) getting all connected components (rows which can't be divided) and finding their attributes
    if verbose:
        print('getting all ccs and finding their attributes:')

    ccs = []
    for indexes in (tqdm(nx.connected_components(graph)) if verbose else nx.connected_components(graph)):
        indexes = list(indexes)
        rows = df.loc[indexes]
        ccs.append({
            'indexes' : indexes,
            'min_action_date' : rows['action_date'].min(),
            'max_action_date' : rows['action_date'].max(),
            'pos_count' : rows['is_double'].sum()
        })

    # 5) finding optimal dataset division (action_date condition isn't fully meet)
    if verbose:
        print('finding optimal dataset division:')

    ccs.sort(key=lambda x : x['min_action_date'])

    num_pos = df['is_double'].sum()
    pos_frac = num_pos / len(df)

    train_num_pos = 0
    train_size = 0
    best_score = gamma/2 + (1 - gamma) * train_frac**2
    best_division = 0
    for division, component in (tqdm(enumerate(ccs, start=1)) if verbose else enumerate(ccs, start=1)):
        train_num_pos += component['pos_count']
        train_size += len(component['indexes'])

        train_pos_frac = train_num_pos / train_size
        val_pos_frac = (num_pos - train_num_pos) / max(len(df) - train_size, 1)
        current_train_frac = train_size / len(df)

        # score of current division
        score = gamma / 2 * (pos_frac - train_pos_frac)**2 + \
                gamma / 2 * (pos_frac - val_pos_frac)**2 + \
                (1 - gamma) * (train_frac - current_train_frac)**2

        if score < best_score:
            best_score = score
            best_division = division

    # 6) performing division
    train_ccs = ccs[:best_division]
    val_ccs = ccs[best_division:] if best_division < len(ccs) else []

    train_indexes = [index for component in train_ccs for index in component['indexes']]
    val_indexes = [index for component in val_ccs for index in component['indexes']]

    train_df = df.loc[train_indexes]
    val_df = df.loc[val_indexes]

    return train_df, val_df

def save_indexes(train_indexes: list[int], val_indexes: list[int], file_path: str):
    with open(file_path, 'w') as f:
        json.dump({'train_indexes' : list(map(int, train_indexes)), 'val_indexes' : list(map(int, val_indexes))}, f)

def load_indexes(file_path: str):
    with open(file_path, 'r') as f:
        data = json.load(f)
        train_indexes = data['train_indexes']
        val_indexes = data['val_indexes']

        return train_indexes, val_indexes

def clean_dataset(df: pd.DataFrame, is_test=False):
    # fixing dtypes
    df['base_item_id'] = df['base_item_id'].astype('string')
    df['cand_item_id'] = df['cand_item_id'].astype('string')
    if not is_test:
        df['action_date'] = pd.to_datetime(df['action_date'], format='%Y-%m-%d')
    df['base_title'] = df['base_title'].astype('string')
    df['cand_title'] = df['cand_title'].astype('string')
    df['base_description'] = df['base_description'].astype('string')
    df['cand_description'] = df['cand_description'].astype('string')
    df['base_category_name'] = df['base_category_name'].astype('string')
    df['cand_category_name'] = df['cand_category_name'].astype('string')
    df['base_subcategory_name'] = df['base_subcategory_name'].astype('string')
    df['cand_subcategory_name'] = df['cand_subcategory_name'].astype('string')
    df['base_param1'] = df['base_param1'].astype('string')
    df['cand_param1'] = df['cand_param1'].astype('string')
    df['base_param2'] = df['base_param2'].astype('string')
    df['cand_param2'] = df['cand_param2'].astype('string')
    df['base_count_images'] = df['base_count_images'].astype('Int64')
    df['cand_count_images'] = df['cand_count_images'].astype('Int64')
    df['base_title_image'] = df['base_title_image'].astype('string')
    df['cand_title_image'] = df['cand_title_image'].astype('string')
    if not is_test:
        df['is_double'] = df['is_double'].astype('bool')

    # turning invalid values to nan
    df['base_price'] = df['base_price'].replace(-1, np.nan)
    df['cand_price'] = df['cand_price'].replace(-1, np.nan)

    return df


def clean_dataset_and_delete_features(df: pd.DataFrame, is_test=False):
    columns = [
            'group_id',
            'base_item_id',
            'cand_item_id',
            'base_title_image',
            'cand_title_image',
            'action_date',
            'base_title',
            'cand_title',
            'base_description',
            'cand_description',
            'base_json_params',
            'cand_json_params',
            'base_text',
            'cand_text',
            'json_base_text',
            'json_cand_text',
            'processed_base',
            'processed_cand',
            ]
    columns = df.columns.intersection(columns)
    df.drop(
        columns=columns,
        axis=1,
        inplace=True)
    # fixing dtypes
    if 'base_category_name' in df.columns:
        df['base_category_name'] = df['base_category_name'].astype('category')
    if 'cand_category_name' in df.columns:
        df['cand_category_name'] = df['cand_category_name'].astype('category')
    if 'base_subcategory_name' in df.columns:
        df['base_subcategory_name'] = df['base_subcategory_name'].astype('category')
    if 'cand_subcategory_name' in df.columns:
        df['cand_subcategory_name'] = df['cand_subcategory_name'].astype('category')
    if 'base_param1' in df.columns:
        df['base_param1'] = df['base_param1'].astype('category')
    if 'cand_param1' in df.columns:
        df['cand_param1'] = df['cand_param1'].astype('category')
    if 'base_param2' in df.columns:
        df['base_param2'] = df['base_param2'].astype('category')
    if 'cand_param2' in df.columns:
        df['cand_param2'] = df['cand_param2'].astype('category')
    if 'base_count_images' in df.columns:
        df['base_count_images'] = df['base_count_images'].astype('Int64')
    if 'cand_count_images' in df.columns:
        df['cand_count_images'] = df['cand_count_images'].astype('Int64')
    if 'is_same_location' in df.columns:
        df['is_same_location'] = df['is_same_location'].astype('bool')
    if 'is_same_region' in df.columns:
        df['is_same_region'] = df['is_same_region'].astype('bool')
    if 'same_title_image' in df.columns:
        df['same_title_image'] = df['same_title_image'].astype('bool')
    if not is_test and 'is_double' in df.columns:
        df['is_double'] = df['is_double'].astype('bool')
    unnamed_col = df.columns[df.columns.str.startswith('Unnamed')]
    df.drop(unnamed_col, axis=1, inplace=True)
    return df