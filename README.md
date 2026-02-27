# Генератор Telegram-ботов через LangChain

Проект содержит два скрипта для автоматической генерации кода Telegram-ботов по текстовому описанию. Каждый скрипт реализует цепочку из 5 звеньев LangChain: анализ → сбор знаний → структура → генерация кода → ревью.

## Скрипты

| Скрипт | Назначение |
|--------|-----------|
| `script.py` | Генерация произвольного Telegram-бота по описанию |
| `myscript.py` | Генерация Telegram-бота для создания статей (с учётом SEO, тона, бренд-гайда) |

## Цепочка (5 звеньев)

1. **analysis_chain** — бриф → формальное ТЗ (бренд-гайд, тон, SEO, темы, риски)
2. **tools_chain** — сбор и конденсация знаний (spec, claims, SEO-ключи)
3. **structure_chain** — проектирование структуры кода (роутеры, хендлеры, функции)
4. **code_chain** — генерация полного кода бота на aiogram 3.x + OpenAI API
5. **review_chain** — проверка синтаксиса, импортов, структуры запуска

## Требования

- Python 3.10+
- OpenAI API ключ
- Telegram Bot Token (для запуска сгенерированного бота)

## Установка

```bash
pip install -r requirements.txt
```

## Переменные окружения

Создайте файл `.env` в корне проекта:

| Переменная | Описание | По умолчанию |
|------------|----------|-------------|
| `OPENAI_API_KEY` | Ключ API OpenAI (обязательно) | — |
| `OPENAI_MODEL` | Модель LLM | `gpt-4o-mini` |
| `OPENAI_API_BASE` | Базовый URL (для совместимых API) | `https://api.openai.com/v1` |
| `TEMPERATURE` | Температура генерации | `0.3` |
| `LOG_LEVEL` | Уровень логирования | `INFO` |
| `BOT_TOKEN` | Токен Telegram-бота (для запуска сгенерированного бота) | — |

## Использование

### script.py — произвольный бот

```bash
python script.py "Бот, который отправляет случайные мемы"
python script.py "Описание бота" output.py
```

### myscript.py — бот для генерации статей

```bash
python myscript.py "Статья о котиках"
python myscript.py "Обзор лучших фреймворков для Python" my_bot.py
```

Результат — файл `generated_bot.py` (или указанный) с рабочим кодом на aiogram 3.x.

## Запуск сгенерированного бота

```bash
python generated_bot.py
python my_bot.py
```

Бот читает `BOT_TOKEN` и `OPENAI_API_KEY` из `.env`.

## Стек

- [LangChain](https://python.langchain.com/) — оркестрация цепочки промптов
- [OpenAI API](https://platform.openai.com/) — генерация текста и кода
- [aiogram 3.x](https://docs.aiogram.dev/) — фреймворк для Telegram-ботов
