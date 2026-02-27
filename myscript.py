#!/usr/bin/env python3
"""
Пайплайн генерации Telegram-бота для создания статей.
LangChain цепочка из 5 звеньев:
  analysis -> tools -> structure -> code -> review
"""

import ast
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _get_llm():
    kwargs = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": float(os.getenv("TEMPERATURE", "0.3")),
    }
    if base := os.getenv("OPENAI_API_BASE"):
        kwargs["base_url"] = base
    return ChatOpenAI(**kwargs)


# ---------------------------------------------------------------------------
# 1) analysis_chain — бриф → формальное ТЗ для генерации статьи
# ---------------------------------------------------------------------------
analysis_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Ты — аналитик контент-стратегии. Получи от пользователя краткий бриф "
        "и верни формальное техническое задание для Telegram-бота, который будет "
        "генерировать статьи.\n\n"
        "Формат ответа — строго JSON без markdown:\n"
        "{{\n"
        '  "topic": "основная тема статьи",\n'
        '  "brand_guide": "тон, стиль, голос бренда — по контексту брифа",\n'
        '  "tone_examples": ["пример фразы в нужном тоне", "..."],\n'
        '  "seo_requirements": {{\n'
        '    "primary_keywords": ["ключ1", "ключ2"],\n'
        '    "secondary_keywords": ["доп1", "доп2"],\n'
        '    "meta_description_hint": "краткое описание для meta"\n'
        "  }},\n"
        '  "mandatory_topics": ["обязательная тема 1", "..."],\n'
        '  "forbidden_topics": ["запрещённая тема 1", "..."],\n'
        '  "target_audience": "описание ЦА",\n'
        '  "article_length_words": 800,\n'
        '  "risks": ["риск 1", "..."]\n'
        "}}"
    )),
    ("human", "{description}"),
])
analysis_chain = analysis_prompt | _get_llm() | StrOutputParser()

# ---------------------------------------------------------------------------
# 2) tools_chain — сбор, фильтрация и конденсация знаний
# ---------------------------------------------------------------------------
tools_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Ты — исследователь. На основе ТЗ собери необходимые знания для "
        "генерации статьи в Telegram-боте.\n\n"
        "Формат ответа — строго JSON без markdown:\n"
        "{{\n"
        '  "spec": {{\n'
        '    "article_type": "обзор | гайд | лонгрид | новость",\n'
        '    "structure_type": "listicle | narrative | how-to | comparison",\n'
        '    "word_count": 800,\n'
        '    "sections_count": 5\n'
        "  }},\n"
        '  "claims_to_verify": [\n'
        '    "утверждение, которое нужно проверить перед публикацией"\n'
        "  ],\n"
        '  "seo_keys": {{\n'
        '    "title_keywords": ["ключ для заголовка"],\n'
        '    "h2_keywords": ["ключи для подзаголовков"],\n'
        '    "density_target": 1.5\n'
        "  }},\n"
        '  "reference_sources": ["тип источника 1", "тип источника 2"],\n'
        '  "content_constraints": ["ограничение 1"]\n'
        "}}"
    )),
    ("human", "ТЗ (анализ):\n{analysis}\n\nСобери знания."),
])
tools_chain = tools_prompt | _get_llm() | StrOutputParser()

# ---------------------------------------------------------------------------
# 3) structure_chain — создание структуры кода бота
# ---------------------------------------------------------------------------
structure_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Ты — проектировщик Telegram-ботов. Создай структуру кода бота, "
        "который генерирует статьи по запросу пользователя через LLM.\n\n"
        "Входные данные: Spec, Evidence_notebook (знания), Curated_sources, "
        "Section_budget.\n\n"
        "Формат ответа — строго JSON без markdown:\n"
        "{{\n"
        '  "routers": [\n'
        '    {{"name": "main", "handlers": ["/start", "/help", "/generate"]}}\n'
        "  ],\n"
        '  "handlers": [\n'
        '    {{"route": "/start", "type": "command", "description": "приветствие"}},\n'
        '    {{"route": "/help", "type": "command", "description": "справка"}},\n'
        '    {{"route": "/generate", "type": "command", "description": "запуск генерации статьи"}},\n'
        '    {{"route": "text", "type": "message", "description": "приём темы и генерация"}}\n'
        "  ],\n"
        '  "functions": [\n'
        '    "generate_article(topic, spec) — вызов LLM для генерации статьи",\n'
        '    "format_article(raw_text) — постобработка и форматирование",\n'
        '    "main() — точка входа"\n'
        "  ],\n"
        '  "section_budget": {{\n'
        '    "intro": 100,\n'
        '    "body_per_section": 150,\n'
        '    "conclusion": 100\n'
        "  }},\n"
        '  "flow": "start → пользователь пишет тему → /generate или текст → generate_article → format → ответ"\n'
        "}}"
    )),
    ("human",
     "Spec (анализ):\n{analysis}\n\n"
     "Evidence_notebook (знания):\n{tools}\n\n"
     "Создай структуру кода бота."),
])
structure_chain = structure_prompt | _get_llm() | StrOutputParser()

# ---------------------------------------------------------------------------
# 4) code_chain — генерация полного кода Telegram-бота
# ---------------------------------------------------------------------------
code_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Ты — эксперт по Python и aiogram 3.x. Сгенерируй полный рабочий код "
        "Telegram-бота, который генерирует статьи с помощью OpenAI API.\n\n"
        "Жёсткие требования:\n"
        "- Только Python-код, без markdown и пояснений\n"
        "- aiogram 3.x: from aiogram import Bot, Dispatcher, F, Router\n"
        "- from aiogram.types import Message\n"
        "- from aiogram.filters import CommandStart, Command\n"
        "- Все обработчики — async def\n"
        "- Токен бота: os.getenv('BOT_TOKEN')\n"
        "- OpenAI API ключ: os.getenv('OPENAI_API_KEY')\n"
        "- from dotenv import load_dotenv; load_dotenv() — в начале\n"
        "- dp = Dispatcher(); router = Router(); dp.include_router(router)\n"
        "- Точка входа: async def main() -> None, внутри bot = Bot(token=...), "
        "await dp.start_polling(bot)\n"
        "- if __name__ == '__main__': asyncio.run(main())\n"
        "- Никаких заглушек — код должен запускаться\n"
        "- Для генерации статьи используй openai.AsyncOpenAI и chat.completions.create\n"
        "- Системный промпт для генерации статьи должен включать: тему, "
        "SEO-ключи, тон, структуру из acceptance_criteria\n"
        "- Постобработка: обрезать markdown-артефакты, ограничить длину для Telegram (4096 символов), "
        "разбить длинный текст на части\n"
        "- Обработка ошибок: try/except при вызове OpenAI\n"
        "- Команды: /start, /help, /generate <тема>, а также приём темы обычным текстом\n\n"
        "Acceptance criteria из ТЗ:\n{analysis}\n"
    )),
    ("human",
     "Curated sources (инструменты):\n{tools}\n\n"
     "Structured plan (структура):\n{structure}\n\n"
     "Сгенерируй полный код бота."),
])
code_chain = code_prompt | _get_llm() | StrOutputParser()

# ---------------------------------------------------------------------------
# 5) review_chain — проверка и исправление кода
# ---------------------------------------------------------------------------
review_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "Проверь Python-код Telegram-бота на:\n"
        "1. Синтаксические ошибки (код должен проходить ast.parse)\n"
        "2. Корректная структура запуска: async def main, dp.start_polling, asyncio.run(main())\n"
        "3. Корректные импорты: aiogram, asyncio, os, dotenv, openai\n"
        "4. Все хендлеры — async def\n"
        "5. Нет дублирующихся роутов\n"
        "6. load_dotenv() вызывается до os.getenv\n\n"
        "Если код корректен — верни его БЕЗ ИЗМЕНЕНИЙ.\n"
        "Если есть ошибки — исправь и верни исправленный код.\n"
        "Ответ — ТОЛЬКО Python-код, без markdown, без ```python, без пояснений."
    )),
    ("human", "{code}"),
])
review_chain = review_prompt | _get_llm() | StrOutputParser()


# ---------------------------------------------------------------------------
# Утилиты
# ---------------------------------------------------------------------------

def extract_json_block(text: str) -> str:
    text = text.strip()
    start = text.find("{")
    if start == -1:
        return "{}"
    depth = 0
    for i, c in enumerate(text[start:], start):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:]


def parse_json_output(raw: str) -> str:
    try:
        parsed = json.loads(extract_json_block(raw))
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    except Exception:
        return raw


def extract_code(text: str) -> str:
    text = text.strip()
    if "```python" in text:
        start = text.find("```python") + len("```python")
        end = text.find("```", start)
        if end != -1:
            return text[start:end].strip()
    if "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        if end != -1:
            return text[start:end].strip()
    return text


def validate_syntax(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


# ---------------------------------------------------------------------------
# Оркестрация: description → файл с ботом
# ---------------------------------------------------------------------------

def run_pipeline(description: str, output_path: str = "generated_bot.py") -> str:
    logger.info("=" * 60)
    logger.info("Запуск пайплайна генерации бота для статей")
    logger.info("Тема: %s", description)
    logger.info("=" * 60)

    # 1) analysis
    logger.info("[1/5] analysis_chain — формируем ТЗ")
    analysis_raw = analysis_chain.invoke({"description": description})
    analysis = parse_json_output(analysis_raw)
    logger.info("Анализ готов")

    # 2) tools
    logger.info("[2/5] tools_chain — сбор знаний")
    tools_raw = tools_chain.invoke({"analysis": analysis})
    tools = parse_json_output(tools_raw)
    logger.info("Знания собраны")

    # 3) structure
    logger.info("[3/5] structure_chain — проектирование структуры")
    structure_raw = structure_chain.invoke({"analysis": analysis, "tools": tools})
    structure = parse_json_output(structure_raw)
    logger.info("Структура готова")

    # 4) code
    logger.info("[4/5] code_chain — генерация кода")
    code_raw = code_chain.invoke({
        "analysis": analysis,
        "tools": tools,
        "structure": structure,
    })
    code = extract_code(code_raw)

    # 5) review
    logger.info("[5/5] review_chain — ревью кода")
    reviewed_raw = review_chain.invoke({"code": code})
    reviewed = extract_code(reviewed_raw)

    ok, err = validate_syntax(reviewed)
    if ok:
        code = reviewed
        logger.info("Ревью пройдено, синтаксис корректен")
    else:
        logger.warning("Ревью вернуло код с ошибкой синтаксиса: %s", err)
        ok_orig, _ = validate_syntax(code)
        if ok_orig:
            logger.info("Используем код до ревью (он корректен)")
        else:
            logger.warning("Оба варианта кода содержат ошибки — сохраняем результат ревью")
            code = reviewed

    Path(output_path).write_text(code, encoding="utf-8")
    logger.info("Бот сохранён: %s", output_path)
    logger.info("=" * 60)
    return output_path


def main():
    if len(sys.argv) < 2:
        print('Использование: python myscript.py "Тема статьи" [output.py]')
        print('Пример:        python myscript.py "Статья о котиках"')
        sys.exit(1)

    description = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "my_bot.py"
    run_pipeline(description, output)


if __name__ == "__main__":
    main()
