FROM nvidia/cuda:12.4.0-base-ubuntu20.04

# Установка базовых утилит и отключение интерактивных запросов
ENV DEBIAN_FRONTEND=noninteractive

# Добавление репозитория с новыми версиями Python
RUN apt-get update && apt-get install -y \
    software-properties-common \
    curl \
    wget \
    gnupg \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update

# Установка Python 3.12 и необходимых пакетов
RUN apt-get install -y \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    python3-pip \
    build-essential \
    git \
    make \
    && rm -rf /var/lib/apt/lists/*

# Создание симлинков для Python 3.12
RUN ln -sf /usr/bin/python3.12 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.12 /usr/bin/python

# Установка pip для Python 3.12
RUN wget https://bootstrap.pypa.io/get-pip.py && \
    python3 get-pip.py && \
    rm get-pip.py

# Установка Poetry через официальный установщик
RUN curl -sSL https://install.python-poetry.org | python3 - && \
    ln -sf /root/.local/bin/poetry /usr/local/bin/poetry

# Добавление Poetry в PATH
ENV PATH="/root/.local/bin:$PATH"

# Настройка рабочей директории
WORKDIR /app

# Копирование файлов конфигурации Poetry
COPY pyproject.toml README.md ./

# Настройка Poetry перед использованием
RUN poetry config virtualenvs.create false

# Копирование исходного кода
COPY src ./src/
COPY tests ./tests/

# Установка зависимостей через Poetry
RUN poetry install --no-interaction --no-ansi

# Копирование остальных файлов проекта
COPY . .

# Запуск оболочки по умолчанию
CMD ["/bin/bash"]