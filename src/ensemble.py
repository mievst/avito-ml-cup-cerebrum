import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import numpy as np
from tqdm import tqdm
import glob
import os
import pyarrow.dataset as ds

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

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
import numpy as np
import pyarrow.parquet as pq

torch.manual_seed(42)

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

ImageFile.LOAD_TRUNCATED_IMAGES = True

class ResidualBlock(nn.Module):
    """Residual блок с улучшениями"""

    def __init__(self, input_dim, output_dim, dropout):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, output_dim)
        self.linear2 = nn.Linear(output_dim, output_dim)
        self.ln1 = nn.LayerNorm(output_dim)
        self.ln2 = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()

        # Projection для skip connection если размеры не совпадают
        self.skip_connection = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

    def forward(self, x):
        residual = self.skip_connection(x)

        out = self.linear1(x)
        out = self.ln1(out)
        out = self.gelu(out)
        out = self.dropout(out)

        out = self.linear2(out)
        out = self.ln2(out)

        return self.gelu(out + residual)

class EnsembleModel(nn.Module):
    def __init__(self, image_input_dim, tabular_input_dim, hidden_dim=128, num_classes=2, num_heads=4, dropout=0.1):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Энкодеры
        self.image_encoder = self._make_encoder(image_input_dim, hidden_dim, dropout)
        self.tabular_encoder = self._make_encoder(tabular_input_dim, hidden_dim, dropout)

        # Cross-attention между модальностями
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )

        # Финальный классификатор
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim // 2, num_classes)
        )

    def _make_encoder(self, input_dim, hidden_dim, dropout=0.1):
        return nn.Sequential(
            # First block
            ResidualBlock(input_dim, hidden_dim * 2, dropout),
            ResidualBlock(hidden_dim * 2, hidden_dim * 2, dropout),

            # Second block
            ResidualBlock(hidden_dim * 2, hidden_dim, dropout),
            ResidualBlock(hidden_dim, hidden_dim, dropout),

            # Final projection
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
    def forward(self, img_head, tabular_head):
        # Получаем представления
        img_features = self.image_encoder(img_head).unsqueeze(1)  # [batch, 1, hidden_dim]
        tab_features = self.tabular_encoder(tabular_head).unsqueeze(1)  # [batch, 1, hidden_dim]

        # Cross-attention: изображение обращается к табличным данным
        img_attended, _ = self.cross_attention(
            query=img_features,
            key=tab_features,
            value=tab_features
        )

        # Cross-attention: табличные данные обращаются к изображению
        tab_attended, _ = self.cross_attention(
            query=tab_features,
            key=img_features,
            value=img_features
        )

        # Объединяем
        combined = torch.cat([
            img_attended.squeeze(1),
            tab_attended.squeeze(1)
        ], dim=1)

        return self.classifier(combined)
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

class SimpleEnsembleDataset(Dataset):
    def __init__(self, data: pd.DataFrame, labels: np.ndarray):
        self.data = data
        self.labels = labels



    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        row = self.data.iloc[idx].copy()

        img_embedding_distance = row.pop('img_embedding_distance')

        features = {
            "tabular_head": torch.tensor(row.values.astype(np.float32), dtype=torch.float32),
            "img_head": torch.tensor(img_embedding_distance, dtype=torch.float32),
        }

        return features, torch.tensor(self.labels[idx], dtype=torch.long)

class EnsembleDataset(Dataset):
    def __init__(self, dataset_type: str, n_samples: int, cfg: DictConfig, directory: str = './data/tables',
                               check_images: bool = True, image_folder: str = './data/images/train/valid_images',
                               balanced: bool = True):
        self.dataset_type = dataset_type
        self.n_samples = n_samples
        self.directory = directory
        self.check_images = check_images
        self.image_folder = image_folder
        self.balanced = balanced
        self.cfg = cfg
        if self.dataset_type == 'train':
            self.is_test = False
        elif self.dataset_type == 'test':
            self.is_test = True

        self.pattern = os.path.join(directory, f"{dataset_type}_part_*.snappy.parquet")
        self.files = glob.glob(self.pattern)
        self.data = None
        self.extractor_names = self.cfg.get("image_feature_extractors", [])
        self.extractors = [IMAGE_FEATURE_EXTRACTORS[name]() for name in self.extractor_names]
        self.row_counts = []
        for fn in self.files:
            pf = pq.ParquetFile(fn)
            cnt = sum(pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups))
            self.row_counts.append(cnt)
            # префиксная сумма: [0, c1, c1+c2, ...]
            self.cum_counts = np.cumsum([0] + self.row_counts)

    def __len__(self):
        # последняя префиксная сумма — общее число строк
        return self.n_samples
        #return int(self.cum_counts[-1])

    def __getitem__(self, idx):
        count = 0
        for file in self.files:
            if os.path.exists(file):
                self.data = ds.dataset(file, format="parquet")
                if count + self.data.count_rows() > idx:
                    for batch in self.data.to_batches(batch_size=1):
                        for row in batch.to_pandas().itertuples(index=False):
                            if count == idx:
                                return self.preprocess(row, self.cfg, is_test=self.is_test)
                            count += 1
        raise IndexError("Index out of range")

    def preprocess(self, df, cfg: DictConfig, is_test=False):
         # 1. Извлечение признаков из изображений
        mode = 'test' if self.dataset_type == 'test' else 'train'
        img_dir = getattr(self.cfg, f"{mode}_img_dir")

        # Предполагаем, что в DataFrame колонки 'base_title_image' и 'cand_title_image'
        base_img = df[df.index[0], 'base_title_image']
        cand_img = df[df.index[0], 'cand_title_image']
        base_emb = extract_features(os.path.join(img_dir, f"{base_img}.jpg"), self.extractors)
        cand_emb = extract_features(os.path.join(img_dir, f"{cand_img}.jpg"), self.extractors)

        # 2. Вычисление метрик расстояний
        if base_emb.shape != cand_emb.shape:
            min_shape = min(base_emb.shape[0], cand_emb.shape[0])
            base_emb = base_emb[:min_shape]
            cand_emb = cand_emb[:min_shape]
        metrics = similarity_metrics(base_emb, cand_emb)

        # Собираем все фичи в dict
        features = {
            'img_cosine': torch.tensor(metrics['cosine'], dtype=torch.float32),
            'img_euclidean': torch.tensor(metrics['euclidean'], dtype=torch.float32),
            'img_manhattan': torch.tensor(metrics['manhattan'], dtype=torch.float32),
        }

        df['img_embedding_distance'] = np.array(features['img_cosine'])
        df['img_embedding_distance'] = df['img_embedding_distance'].astype('float32')
        df['img_embedding_distance'] = df['img_embedding_distance'].fillna(df['img_embedding_distance'].mean())

        df['img_euclidean_distance'] = np.array(features['img_euclidean'])
        df['img_euclidean_distance'] = df['img_euclidean_distance'].astype('float32')
        df['img_euclidean_distance'] = df['img_euclidean_distance'].fillna(df['img_euclidean_distance'].mean())


        df['img_manhattan_distance'] = np.array(features['img_manhattan'])
        df['img_manhattan_distance'] = df['img_manhattan_distance'].astype('float32')
        df['img_manhattan_distance'] = df['img_manhattan_distance'].fillna(df['img_manhattan_distance'].mean())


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
        df["count_images_diff"] = (df["base_count_images"] - df["cand_count_images"]).astype('float32')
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

        df['embedding_distance'] = df['embedding_distance'].fillna(-1)
        df['tfidf_similarity'] = df['tfidf_similarity'].fillna(-1)
        df['cross_score'] = df['cross_score'].fillna(-1)
        df['json_embedding_distance'] = df['json_embedding_distance'].fillna(-1)
        df['params_distances'] = df['params_distances'].fillna(-1)
        df['price_diff'] = df['price_diff'].fillna(-1)
        df['count_images_diff'] = df['count_images_diff'].fillna(-1)

        # Преобразуем все оставшиеся столбцы в тензоры
        for col in df.columns:
            if col.endswith('_image'):  # уже обработали
                continue
            val = df.at[df.index[0], col]
            if pd.api.types.is_numeric_dtype(df[col]):
                features[col] = torch.tensor(val, dtype=torch.float32)
            else:
                # категориальные можно конвертировать или оставить как int
                features[col] = torch.tensor(val, dtype=torch.long)

        # 4. Отделяем метку (предполагается столбец 'target')
        if 'is_double' in df.columns:
            y = torch.tensor(df.at[df.index[0], 'is_double'], dtype=torch.long)
            features.pop('is_double', None)
        else:
            y = torch.tensor(-1, dtype=torch.long)  # или другой дефолт

        features = {
            "tabular_head": torch.stack(list(features.values()), dim=0),
            "img_cosine": torch.tensor(0, dtype=torch.float32),
        }
        return features, y
class EnsembleClassifier:
    def __init__(self, model_cls, model_kwargs=None, device='cpu', lr=1e-3,
                 epochs=10, batch_size=32, cv: int = 1,
                 # Новые параметры для оптимизации
                 mixed_precision=True, gradient_clip=1.0,
                 scheduler_type='cosine', warmup_epochs=2,
                 early_stopping_patience=5, accumulation_steps=1,
                 checkpoint_dir='checkpoints'):
        """
        Оптимизированный классификатор с поддержкой mixed precision,
        gradient accumulation и других оптимизаций

        Args:
            mixed_precision: использовать AMP для экономии памяти
            gradient_clip: gradient clipping для стабильности
            scheduler_type: 'cosine', 'step', или None
            warmup_epochs: количество эпох для warm-up
            early_stopping_patience: терпение для early stopping
            accumulation_steps: шаги накопления градиентов
        """
        self.model_cls = model_cls
        self.model_kwargs = model_kwargs or {}
        self.device = device
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.cv = cv

        # Оптимизации
        self.mixed_precision = mixed_precision and device != 'cpu'
        self.gradient_clip = gradient_clip
        self.scheduler_type = scheduler_type
        self.warmup_epochs = warmup_epochs
        self.early_stopping_patience = early_stopping_patience
        self.accumulation_steps = accumulation_steps

        self.criterion = self._focal_loss  # Заменяем на focal loss
        self.folds = []
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = torch.amp.GradScaler("cuda") if self.mixed_precision else None
        self.class_weights = None
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.threshold = 0.5  # Порог для бинарной классификации

    def _focal_loss(self, y_pred, y_true, weights=None, alpha=1.0, gamma=2.0):
        """Focal loss для лучшей работы с несбалансированными классами"""
        ce_loss = F.cross_entropy(y_pred, y_true, weight=weights, reduction='none')
        pt = torch.exp(-ce_loss)
        pt = torch.clamp(pt, min=1e-7, max=1.0)
        focal_loss = alpha * (1 - pt) ** gamma * ce_loss
        return focal_loss.mean()

    def get_class_weights(self, y):
        """Улучшенное вычисление весов классов"""
        unique, counts = np.unique(y, return_counts=True)
        total = len(y)
        weights = torch.tensor([total / (len(unique) * count) for count in counts],
                             dtype=torch.float32)
        return weights.to(self.device)

    def _init_model(self):
        """Инициализация модели с оптимизациями"""
        self.model = self.model_cls(**self.model_kwargs).to(self.device)

        # Оптимизатор с улучшенными параметрами
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )

        # Scheduler
        if self.scheduler_type == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.epochs
            )
        elif self.scheduler_type == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=self.epochs//3, gamma=0.1
            )
        else:
            self.scheduler = None

    def _prepare_batch(self, x_batch):
        if isinstance(x_batch, dict):
            return {k: v.to(self.device, non_blocking=True) for k, v in x_batch.items()}
        else:
            return x_batch.to(self.device, non_blocking=True)

    def _warmup_lr(self, epoch, base_lr):
        """Linear warmup для первых эпох"""
        if epoch < self.warmup_epochs:
            return base_lr * (epoch + 1) / self.warmup_epochs
        return base_lr

    def _train_one_fold(self, train_idx, val_idx, dataset):
        self._init_model()

        # DataLoader с оптимизациями
        train_loader = DataLoader(
            Subset(dataset, train_idx),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,  # Увеличиваем workers для ускорения
            pin_memory=True if self.device != 'cpu' else False,
            persistent_workers=True
        )

        val_loader = DataLoader(
            Subset(dataset, val_idx),
            batch_size=self.batch_size * 2,  # Больший batch для валидации
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device != 'cpu' else False
        )

        best_val_loss = float('inf')
        best_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            # Warmup
            if epoch < self.warmup_epochs:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = self._warmup_lr(epoch, self.lr)

            # Training
            self.model.train()
            total_train_loss = 0.0
            num_batches = 0

            self.optimizer.zero_grad()

            for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
                x = self._prepare_batch(x_batch)
                y = y_batch.to(self.device, non_blocking=True).squeeze()

                # Mixed precision forward
                if self.mixed_precision:
                    with torch.amp.autocast("cuda"):
                        logits = self.model(**x) if isinstance(x, dict) else self.model(x)
                        loss = self.criterion(logits, y, self.class_weights) / self.accumulation_steps

                    with torch.autograd.detect_anomaly():
                        self.scaler.scale(loss).backward()

                    if (batch_idx + 1) % self.accumulation_steps == 0:
                        if self.gradient_clip > 0:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                else:
                    logits = self.model(**x) if isinstance(x, dict) else self.model(x)
                    loss = self.criterion(logits, y, self.class_weights) / self.accumulation_steps
                    with torch.autograd.detect_anomaly():
                        loss.backward()

                    if (batch_idx + 1) % self.accumulation_steps == 0:
                        if self.gradient_clip > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                total_train_loss += loss.item() * self.accumulation_steps * y.size(0)
                num_batches += 1

            # Validation
            self.model.eval()
            total_val_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x = self._prepare_batch(x_batch)
                    y = y_batch.to(self.device, non_blocking=True).squeeze()

                    if self.mixed_precision:
                        with torch.amp.autocast("cuda"):
                            logits = self.model(**x) if isinstance(x, dict) else self.model(x)
                            loss = self.criterion(logits, y, self.class_weights)
                    else:
                        logits = self.model(**x) if isinstance(x, dict) else self.model(x)
                        loss = self.criterion(logits, y, self.class_weights)

                    total_val_loss += loss.item() * y.size(0)
                    _, predicted = torch.max(logits.data, 1)
                    total += y.size(0)
                    correct += (predicted == y).sum().item()

            avg_train_loss = total_train_loss / len(train_idx)
            avg_val_loss = total_val_loss / len(val_idx)
            val_acc = 100 * correct / total

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

            # Scheduler step
            if self.scheduler and epoch >= self.warmup_epochs:
                self.scheduler.step()

            print(f"Epoch {epoch+1}/{self.epochs} | "
                  f"Train: {avg_train_loss:.4f} | "
                  f"Val: {avg_val_loss:.4f} | "
                  f"Acc: {val_acc:.2f}% | "
                  f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            #Save checkpoint
            self.save_model(os.path.join(self.checkpoint_dir, f"model_epoch_{epoch+1}.pth"))

        self.model.load_state_dict(best_state)
        return self.model, best_val_loss

    def fit(self, dataset):
        # Собираем целевые метки
        targets = []
        for i in range(len(dataset)):
            _, y = dataset[i]
            targets.append(int(y))
        targets = np.array(targets)

        self.class_weights = self.get_class_weights(targets)
        print(f"Class weights: {self.class_weights}")

        if self.cv > 1:
            skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42)
            val_losses = []

            for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(dataset)), targets)):
                print(f"\n=== Training fold {fold+1}/{self.cv} ===")
                best_model, val_loss = self._train_one_fold(train_idx, val_idx, dataset)
                self.folds.append(best_model)
                val_losses.append(val_loss)

                # Освобождаем память
                torch.cuda.empty_cache() if self.device != 'cpu' else None

            print(f"\nCV Results: {np.mean(val_losses):.4f} ± {np.std(val_losses):.4f}")
        else:
            idxs = np.arange(len(dataset))
            best_model, _ = self._train_one_fold(idxs, idxs, dataset)
            self.model = best_model

    def predict_proba(self, dataset):
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device != 'cpu' else False
        )

        models = self.folds if self.cv > 1 else [self.model]
        prob_list = []

        for model in models:
            model.eval()
            fold_probs = []

            with torch.no_grad():
                for x_batch, _ in loader:
                    x = self._prepare_batch(x_batch)

                    if self.mixed_precision:
                        with torch.amp.autocast("cuda"):
                            logits = model(**x) if isinstance(x, dict) else model(x)
                    else:
                        logits = model(**x) if isinstance(x, dict) else model(x)

                    fold_probs.append(F.softmax(logits, dim=1).cpu().numpy())

            prob_list.append(np.vstack(fold_probs))

        return np.mean(np.stack(prob_list), axis=0)

    def predict(self, dataset):
        probs = self.predict_proba(dataset)
        preds = (probs[:, 1] > self.threshold).astype(int)
        return preds

    def extract_features(self, dataset):
        """Извлечение эмбеддингов (последний слой перед классификацией)"""
        if self.model is None:
            raise ValueError("Model not trained yet!")

        # Временно заменяем последний слой на Identity
        original_classifier = self.model.classifier[-1]
        self.model.classifier[-1] = nn.Identity()

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size * 2,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device != 'cpu' else False
        )

        features_list = []
        self.model.eval()

        with torch.no_grad():
            for x_batch, _ in loader:
                x = self._prepare_batch(x_batch)

                if self.mixed_precision:
                    with torch.amp.autocast("cuda"):
                        features = self.model(**x) if isinstance(x, dict) else self.model(x)
                else:
                    features = self.model(**x) if isinstance(x, dict) else self.model(x)

                features_list.append(features.cpu().numpy())

        # Возвращаем оригинальный классификатор
        self.model.classifier[-1] = original_classifier

        return np.vstack(features_list)

    def save_model(self, path):
        """Сохранение модели"""
        torch.save({
            'model_state_dict': self.model.state_dict() if self.model else None,
            'folds': [model.state_dict() for model in self.folds],
            'class_weights': self.class_weights,
            'model_kwargs': self.model_kwargs
        }, path)

    def load_model(self, path):
        """Загрузка модели"""
        checkpoint = torch.load(path, map_location=self.device)
        self.class_weights = checkpoint['class_weights']

        if checkpoint['model_state_dict']:
            self._init_model()
            self.model.load_state_dict(checkpoint['model_state_dict'])

        if checkpoint['folds']:
            self.folds = []
            for fold_state in checkpoint['folds']:
                model = self.model_cls(**self.model_kwargs).to(self.device)
                model.load_state_dict(fold_state)
                self.folds.append(model)