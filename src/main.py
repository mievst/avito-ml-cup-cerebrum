"""Основной модуль проекта."""

import torch


def main() -> None:
    """Основная функция проекта."""
    print("Шаблон ML-проекта запущен!")
    print(f"PyTorch версия: {torch.__version__}")
    print(f"CUDA доступен: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"Количество устройств CUDA: {torch.cuda.device_count()}")
        print(f"Текущее устройство CUDA: {torch.cuda.current_device()}")
        print(f"Название устройства CUDA: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()