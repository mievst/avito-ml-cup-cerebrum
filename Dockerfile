FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# Установка базовых утилит
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    make \
    && rm -rf /var/lib/apt/lists/*

# Установка Poetry
RUN curl -sSL https://install.python-poetry.org | python3 -
ENV PATH="/root/.local/bin:$PATH"

# Настройка рабочей директории
WORKDIR /app

# Копирование файлов конфигурации Poetry
COPY pyproject.toml README.md ./

# Генерация файла poetry.lock на основе pyproject.toml
RUN poetry lock

# Копирование исходного кода
COPY src ./src/
COPY tests ./tests/

# Настройка и установка зависимостей через Poetry
RUN poetry config virtualenvs.create false \
    && poetry install --no-interaction --no-ansi

# Копирование остальных файлов проекта
COPY . .

# Запуск оболочки по умолчанию
CMD ["/bin/bash"]