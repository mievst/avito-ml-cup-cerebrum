import pandas as pd
import numpy as np
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


from src.utils import *


def base_transform(df: pd.DataFrame):
    transformed = pd.DataFrame()
    transformed.index = df.index

    # categorical features
    # raw categories
    mask = df['base_category_name'].isna() | (df['cand_category_name'].notna() & (
        df['base_category_name'] <= df['cand_category_name']))
    transformed['first_category_name'] = np.where(
        mask, df['base_category_name'], df['cand_category_name'])
    transformed['second_category_name'] = np.where(
        mask, df['cand_category_name'], df['base_category_name'])

    # binary match
    mask = df['base_subcategory_name'].isna() | (df['cand_subcategory_name'].notna(
    ) & (df['base_subcategory_name'] <= df['cand_subcategory_name']))
    transformed['first_subcategory_name'] = np.where(
        mask, df['base_subcategory_name'], df['cand_subcategory_name'])
    transformed['second_subcategory_name'] = np.where(
        mask, df['cand_subcategory_name'], df['base_subcategory_name'])

    transformed['is_category_name_same'] = (
        df['base_category_name'] == df['cand_category_name']).astype('Int64')
    transformed['is_subcategory_name_same'] = (
        df['base_subcategory_name'] == df['cand_subcategory_name']).astype('Int64')
    transformed['is_param1_same'] = (
        df['base_param1'] == df['cand_param1']).astype('Int64')
    transformed['is_param2_same'] = (
        df['base_param2'] == df['cand_param2']).astype('Int64')

    # combo match
    transformed['are_same_category_and_subcategory'] = transformed['is_category_name_same'] & transformed['is_subcategory_name_same']
    transformed['are_params_same'] = transformed['is_param1_same'] & transformed['is_param2_same']
    transformed['are_all_categories_same'] = transformed['is_category_name_same'] & transformed[
        'is_subcategory_name_same'] & transformed['is_param1_same'] & transformed['is_param2_same']

    transformed['are_same_category_and_subcategory'] = transformed['are_same_category_and_subcategory'].fillna(
        0)
    transformed['are_params_same'] = transformed['are_params_same'].fillna(0)
    transformed['are_all_categories_same'] = transformed['are_all_categories_same'].fillna(
        0)

    mask = np.ones((len(df),), dtype=bool)
    transformed['category_math_lvl'] = 0
    for col_name in ['is_category_name_same', 'is_subcategory_name_same', 'is_param1_same', 'is_param2_same']:
        np.logical_and(mask, transformed[col_name].fillna(0).values, out=mask)
        category_math_lvl_values = transformed['category_math_lvl'].values
        category_math_lvl_values[mask] += 1

    # price features
    min_price = df[['base_price', 'cand_price']].min(axis=1)
    transformed['log_min_price'] = min_price.where(
        min_price.isna(), np.log1p(min_price))

    max_price = df[['base_price', 'cand_price']].max(axis=1)
    transformed['log_max_price'] = max_price.where(
        max_price.isna(), np.log1p(max_price))

    price_abs_diff = (df['base_price'] - df['cand_price']).abs()
    transformed['log_price_abs_diff'] = price_abs_diff.where(
        price_abs_diff.isna(), np.log1p(price_abs_diff))

    price_rel_diff = (df['base_price'] - df['cand_price']
                      ).abs() / df[['base_price', 'cand_price']].max(axis=1)
    transformed['log_price_rel_diff'] = price_rel_diff.where(
        price_rel_diff.isna(), np.log1p(price_rel_diff))

    price_ratio = min_price / max_price
    transformed['log_price_ratio'] = price_ratio.where(
        price_ratio.isna(), np.log1p(price_ratio))

    # image counts features
    transformed['min_count_images'] = df[[
        'base_count_images', 'cand_count_images']].min(axis=1)
    transformed['max_count_images'] = df[[
        'base_count_images', 'cand_count_images']].max(axis=1)

    transformed['count_images_abs_diff'] = (
        df['base_count_images'] - df['cand_count_images']).abs()
    transformed['count_images_rel_diff'] = transformed['count_images_abs_diff'] / \
        df[['base_count_images', 'cand_count_images']].max(axis=1)
    transformed['count_images_ratio'] = transformed['min_count_images'] / \
        transformed['max_count_images']

    # location features
    transformed['is_same_location'] = df['is_same_location'].astype('Int64')
    transformed['is_same_region'] = df['is_same_region'].astype('Int64')

    transformed = transformed.fillna(np.nan)

    return transformed


def get_base_transformer() -> Pipeline:
    base_transformer = FunctionTransformer(base_transform)

    def clean_column_names(df: pd.DataFrame):
        return df.rename(columns=lambda name: name.split('__')[-1])
    clean_column_names_transformer = FunctionTransformer(clean_column_names)

    base_transform_pipeline = Pipeline([
        ('base_transformer', base_transformer),
        ('one_hot_encoder_step', ColumnTransformer(
            [('one_hot_encoder_ct', OneHotEncoder(sparse_output=False, handle_unknown='ignore'),
            ['first_category_name', 'second_category_name', 'first_subcategory_name', 'second_subcategory_name'])],
            remainder='passthrough')),
        ('one_hot_encoder_clean', clean_column_names_transformer)
        # ('std_scaler_step', ColumnTransformer([
        #     ('std_scaler_ct', StandardScaler(),
        #      ['log_min_price', 'log_max_price', 'log_price_diff', 'log_price_ratio',
        #       'min_count_images', 'max_count_images', 'count_images_diff', 'count_images_ratio'])
        # ], remainder='passthrough'
        # )),
        # ('std_scaler_clean', clean_column_names_transformer),
    ])

    base_transform_pipeline.set_output(transform='pandas')
    return base_transform_pipeline
