"""
Скачивание и проверка поврежденных изображений в архивах
"""
import hashlib
import logging
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import hydra
import requests
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig
from PIL import Image
from tqdm import tqdm


@dataclass
class PathsConfig:
    work_dir: str
    links_file: str
    report_file: str
    valid_images_dir: str


@dataclass
class LoggingConfig:
    level: str
    log_format: str
    file: str


@dataclass
class DownloadConfig:
    chunk_size: int
    timeout: int


@dataclass
class ProcessImagesConfig:
    paths: PathsConfig
    logging: LoggingConfig
    download: DownloadConfig
    supported_formats: List[str]


cs = ConfigStore.instance()
cs.store(name="process_images_config", node=ProcessImagesConfig)


class DamagedFilesReport:
    def __init__(self, report_path: Path) -> None:
        self.report_path = report_path
        self.damaged_files: list[str] = []

        if not self.report_path.exists():
            self._write_header()

    def _write_header(self) -> None:
        with open(self.report_path, 'w', encoding='utf-8') as f:
            f.write("=== Отчет о поврежденных файлах ===\n")
            f.write(
                f"Дата начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 50 + "\n\n")

    def add_damaged_archive(self, url: str, reason: str) -> None:
        entry = f"[АРХИВ] {url}\nПричина: {reason}\n"
        self.damaged_files.append(entry)
        self._append_to_file(entry)

    def add_damaged_image(self, archive_url: str, image_path: str, reason: str) -> None:
        entry = f"[ИЗОБРАЖЕНИЕ] {image_path}\nИз архива: {archive_url}\nПричина: {reason}\n"
        self.damaged_files.append(entry)
        self._append_to_file(entry)

    def _append_to_file(self, entry: str) -> None:
        with open(self.report_path, 'a', encoding='utf-8') as f:
            f.write(entry + "-" * 50 + "\n\n")


def download_file(url: str, dest_path: Path, chunk_size: int, timeout: int, max_retries: int = 5) -> Tuple[bool, str]:
    """Скачивание файла с индикатором прогресса и возможностью повторных попыток"""
    for _ in range(max_retries):
        try:
            response = requests.get(url, stream=True, timeout=timeout)
            response.raise_for_status()
            total_size = int(response.headers.get('content-length', 0))

            with open(dest_path, 'wb') as f, tqdm(
                desc=dest_path.name,
                total=total_size,
                unit='iB',
                unit_scale=True
            ) as pbar:
                for data in response.iter_content(chunk_size=chunk_size):
                    size = f.write(data)
                    pbar.update(size)
            return True, ""
        except Exception as e:
            logging.error("Ошибка при скачивании %s: %s", url, str(e))
    return False, str(e)


def verify_zip(zip_path: Path) -> Tuple[bool, str]:
    """Проверка целостности ZIP архива"""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            result = zf.testzip()
            if result is not None:
                error_msg = f"Поврежденный файл в архиве: {result}"
                logging.error(error_msg)
                return False, error_msg
            return True, ""
    except Exception as e:
        error_msg = f"Ошибка при проверке архива: {str(e)}"
        logging.error("%s - %s", error_msg, zip_path)
        return False, error_msg


def verify_image(image_path: Path) -> Tuple[bool, str]:
    """Проверка читаемости изображения"""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True, ""
    except Exception as e:
        error_msg = f"Ошибка проверки изображения: {str(e)}"
        logging.error("%s - %s", error_msg, image_path)
        return False, error_msg


def calculate_file_hash(file_path: Path) -> str:
    """Вычисляет SHA-256 хэш файла"""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def copy_if_different(src_path: Path, dest_dir: Path) -> Tuple[Path, bool]:
    """
    Копирует файл в целевую директорию, проверяя хэш при конфликте имен.
    Возвращает (путь_назначения, был_ли_скопирован)
    """
    dest_path = dest_dir / src_path.name

    # Если файл с таким именем не существует, просто копируем
    if not dest_path.exists():
        shutil.copy2(src_path, dest_path)
        return dest_path, True

    # Если файл существует, сравниваем хэши
    src_hash = calculate_file_hash(src_path)
    dest_hash = calculate_file_hash(dest_path)

    # Если хэши разные, копируем с новым именем
    if src_hash != dest_hash:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_path = dest_dir / f"{src_path.stem}_{timestamp}{src_path.suffix}"
        shutil.copy2(src_path, dest_path)
        return dest_path, True

    # Если хэши одинаковые, пропускаем копирование
    return dest_path, False


def process_archive(url: str, work_dir: Path, valid_dir: Path, report: DamagedFilesReport, cfg: ProcessImagesConfig) -> bool:
    """Обработка одного архива"""
    archive_name = url.split('/')[-1]
    archive_path = work_dir / archive_name
    extract_dir = work_dir / archive_name.replace('.zip', '')

    logging.info("Начало обработки %s", archive_name)

    # Создаем рабочие директории если их нет
    extract_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    # Скачивание
    success, error = download_file(
        url,
        archive_path,
        cfg.download.chunk_size,
        cfg.download.timeout
    )
    if not success:
        report.add_damaged_archive(url, f"Ошибка скачивания: {error}")
        return False

    # Проверка архива
    success, error = verify_zip(archive_path)
    if not success:
        report.add_damaged_archive(url, f"Ошибка проверки ZIP: {error}")
        archive_path.unlink(missing_ok=True)
        return False

    # Распаковка и проверка изображений
    try:
        with zipfile.ZipFile(archive_path) as zf:
            total_files = len(zf.namelist())
            for i, file in enumerate(zf.namelist()):
                zf.extract(file, extract_dir)
                print(f"Распаковка: {i+1}/{total_files} файлов", end="\r")
        print("\nРаспаковка завершена")

        # Проверяем все изображения
        all_images = []
        for img_format in cfg.supported_formats:
            all_images.extend(list(extract_dir.glob(f'**/*{img_format}')))

        def process_image(img_path: Path) -> None:
            success, error = verify_image(img_path)
            if not success:
                report.add_damaged_image(url, str(img_path), error)
            else:
                # Копируем валидное изображение в общую папку, если оно уникально
                dest_path, was_copied = copy_if_different(img_path, valid_dir)
                if not was_copied:
                    logging.info(
                        "Пропущено дублирующееся изображение: %s", img_path)

        with ThreadPoolExecutor(max_workers=5) as executor:
            list(tqdm(executor.map(process_image, all_images),
                 total=len(all_images), desc="Обработка изображений"))

        # Удаляем временные файлы после успешной обработки
        archive_path.unlink()
        shutil.rmtree(extract_dir)
        logging.info("Архив %s успешно обработан", archive_name)
        return True

    except Exception as e:
        error_msg = f"Ошибка при распаковке/проверке: {str(e)}"
        logging.error("%s - %s", error_msg, archive_name)
        report.add_damaged_archive(url, error_msg)
        archive_path.unlink(missing_ok=True)
        shutil.rmtree(extract_dir, ignore_errors=True)
        return False


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # Конвертируем DictConfig в ProcessImagesConfig
    paths_config = PathsConfig(**cfg.paths)
    logging_config = LoggingConfig(
        level=cfg.logging.level,
        log_format=cfg.logging.format,
        file=cfg.logging.file
    )
    download_config = DownloadConfig(**cfg.download)
    process_config = ProcessImagesConfig(
        paths=paths_config,
        logging=logging_config,
        download=download_config,
        supported_formats=cfg.supported_formats
    )

    # Настройка логирования
    logging.basicConfig(
        level=getattr(logging, process_config.logging.level),
        format=process_config.logging.log_format,
        handlers=[
            logging.FileHandler(process_config.logging.file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    # Создаем рабочие директории
    work_dir = Path(process_config.paths.work_dir)
    valid_dir = Path(process_config.paths.valid_images_dir)
    work_dir.mkdir(exist_ok=True)
    valid_dir.mkdir(exist_ok=True)

    # Инициализируем отчет
    report = DamagedFilesReport(Path(process_config.paths.report_file))

    # Читаем список ссылок
    with open(process_config.paths.links_file, 'r', encoding='utf-8') as f:
        urls = [line.strip() for line in f if line.strip()]

    # Обрабатываем каждый архив
    for url in urls:
        process_archive(url, work_dir, valid_dir, report, process_config)


if __name__ == "__main__":
    main()
