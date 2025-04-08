.PHONY: help setup format lint test clean run docker-build docker-run lock

# Переменные
PYTHON = poetry run python
PROJECT = src

help:
	@echo "Доступные команды:"
	@echo "  make setup       - Установка зависимостей проекта"
	@echo "  make format      - Форматирование кода (black + isort)"
	@echo "  make lint        - Проверка кода линтерами (flake8 + mypy)"
	@echo "  make test        - Запуск тестов"
	@echo "  make clean       - Очистка временных файлов"
	@echo "  make run         - Запуск основного скрипта"
	@echo "  make docker-build - Сборка Docker-образа"
	@echo "  make docker-run  - Запуск контейнера Docker"
	@echo "  make lock        - Обновление файла poetry.lock"

setup:
	poetry install

format:
	$(PYTHON) -m black $(PROJECT) tests
	$(PYTHON) -m isort $(PROJECT) tests

lint:
	$(PYTHON) -m flake8 $(PROJECT) tests
	$(PYTHON) -m mypy $(PROJECT) tests

test:
	$(PYTHON) -m pytest tests -v

clean:
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf **/__pycache__
	rm -rf **/*.pyc
	rm -rf .coverage
	rm -rf htmlcov

run:
	$(PYTHON) -m src.main

docker-build:
	docker build -t $(PROJECT):latest .

docker-run:
	docker run -it --gpus all -v $(PWD):/app $(PROJECT):latest

lock:
	poetry lock