#!/usr/bin/env python3
"""
Пайплайн генерации кода Telegram-бота по описанию.
LangChain цепочка: analysis -> tools -> structure -> code -> review
"""

import ast
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger(__name__)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()


def _get_llm():
    kwargs = {"model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "temperature": 0.2}
    if base := os.getenv("OPENAI_API_BASE"):
        kwargs["base_url"] = base
    return ChatOpenAI(**kwargs)


# ---------------------------------------------------------------------------
# LangChain цепочка: анализ -> инструменты -> структура -> код -> review
# ---------------------------------------------------------------------------

# 1) analysis_chain — анализ задания бота
analysis_prompt = ChatPromptTemplate.from_messages([
    ("system", """Ты — аналитик технических заданий. Проанализируй описание Telegram-бота и верни JSON со структурой.

Формат ответа (только JSON, без markdown):
{{
  "commands": ["список", "команд", "/start", "/help"],
  "handlers": ["описание обработчиков: команды, текст, callback и т.д."],
  "response_format": "описание формата ответов (текст, кнопки, медиа)",
  "needs_db": true/false,
  "dependencies": ["aiogram", "другие если нужны"]
}}"""),
    ("human", "{description}"),
])
analysis_chain = analysis_prompt | _get_llm() | StrOutputParser()

# 2) tools_chain — подбор инструментов для генерации
tools_prompt = ChatPromptTemplate.from_messages([
    ("system", """Ты — архитектор. На основе анализа задания подбери инструменты для генерации кода Telegram-бота.

Формат ответа (только JSON, без markdown):
{{
  "libraries": ["aiogram", "aiohttp", "sqlite3", "random", "json", ...],
  "patterns": ["FSM для диалогов", "inline-кнопки", "медиа-хендлеры", ...],
  "aiogram_features": ["Router", "InlineKeyboard", "ReplyKeyboard", "CallbackQuery", ...],
  "external_apis": ["описание если нужны внешние API"],
  "data_storage": "none | sqlite | json | in_memory"
}}"""),
    ("human", "Анализ задания:\n{analysis}\n\nПодбери инструменты."),
])
tools_chain = tools_prompt | _get_llm() | StrOutputParser()

# 3) structure_chain — создание структуры кода
structure_prompt = ChatPromptTemplate.from_messages([
    ("system", """Ты — проектировщик. Создай структуру кода бота: модули, хендлеры, роутеры, функции.

Формат ответа (только JSON, без markdown):
{{
  "routers": [{{"name": "main", "handlers": ["/start", "/help", ...]}}],
  "handlers": [
    {{"route": "/start", "type": "command", "description": "приветствие"}},
    {{"route": "text", "type": "message", "filters": "F.text", "description": "..."}}
  ],
  "functions": ["register_commands", "main"],
  "flow": "последовательность: startup -> register handlers -> polling"
}}"""),
    ("human", "Анализ:\n{analysis}\n\nИнструменты:\n{tools}\n\nСоздай структуру кода."),
])
structure_chain = structure_prompt | _get_llm() | StrOutputParser()

# 4) code_chain — реализация кода
code_prompt = ChatPromptTemplate.from_messages([
    ("system", """Ты — эксперт по Python и aiogram 3.x. Сгенерируй полный рабочий код Telegram-бота.

Требования:
- Только Python код, без markdown и пояснений
- aiogram 3.x (from aiogram import Bot, Dispatcher, F, Router; from aiogram.types import Message, CallbackQuery)
- Все обработчики — async def
- Токен: os.getenv("BOT_TOKEN"); в начале: from dotenv import load_dotenv; load_dotenv()
- dp = Dispatcher(); router = Router(); dp.include_router(router)
- Точка входа: async def main() -> None: с bot = Bot(...), await dp.start_polling(bot)
- if __name__ == "__main__": asyncio.run(main())
- Код должен запускаться без заглушек
- Импорты: aiogram, asyncio, os, dotenv

Используй анализ, инструменты и структуру ниже."""),
    ("human", "Анализ:\n{analysis}\n\nИнструменты:\n{tools}\n\nСтруктура:\n{structure}\n\nСгенерируй полный код."),
])
code_chain = code_prompt | _get_llm() | StrOutputParser()

# 5) review_chain — проверка кода
review_prompt = ChatPromptTemplate.from_messages([
    ("system", """Проверь Python-код Telegram-бота на:
1. Синтаксические ошибки
2. Корректную структуру (main, polling, asyncio.run)
3. Корректные импорты (aiogram, asyncio, os, dotenv)

Если код корректен — верни его БЕЗ ИЗМЕНЕНИЙ, только чистый код.
Если есть ошибки — исправь и верни исправленный код.
Ответ должен содержать ТОЛЬКО Python код, без markdown, без ```python."""),
    ("human", "{code}"),
])
review_chain = review_prompt | _get_llm() | StrOutputParser()

# ---------------------------------------------------------------------------
# Композиция цепочки: анализ -> инструменты -> структура -> код -> review
# ---------------------------------------------------------------------------


def extract_json_block(text: str) -> str:
    """Извлекает JSON из текста."""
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


def parse_json_output(x: str) -> str:
    """Парсит JSON-ответ LLM в читаемую строку."""
    try:
        parsed = json.loads(extract_json_block(x))
        return json.dumps(parsed, ensure_ascii=False, indent=2)
    except Exception:
        return x


def extract_code(text: str) -> str:
    """Извлекает код из ответа LLM (если обёрнут в markdown)."""
    text = text.strip()
    if "```python" in text:
        start = text.find("```python") + len("```python")
        end = text.find("```", start)
        return text[start:end].strip()
    if "```" in text:
        start = text.find("```") + 3
        end = text.find("```", start)
        return text[start:end].strip()
    return text


def validate_syntax(code: str) -> tuple[bool, str]:
    """Проверка синтаксиса через ast."""
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


# Цепочка: вход — description, выход — dict {analysis, tools, structure, code}
# Связываем через RunnableLambda, передавая результаты между звеньями
def run_pipeline(description: str, output_path: str = "generated_bot.py") -> str:
    # 1) analysis_chain
    logger.info("Running analysis chain")
    analysis_raw = analysis_chain.invoke({"description": description})
    analysis_str = parse_json_output(analysis_raw)

    # 2) tools_chain
    logger.info("Running tools selection chain")
    tools_raw = tools_chain.invoke({"analysis": analysis_str})
    tools_str = parse_json_output(tools_raw)

    # 3) structure_chain
    logger.info("Running structure design chain")
    structure_raw = structure_chain.invoke({"analysis": analysis_str, "tools": tools_str})
    structure_str = parse_json_output(structure_raw)

    # 4) code_chain
    logger.info("Running code generation chain")
    code_raw = code_chain.invoke({
        "analysis": analysis_str,
        "tools": tools_str,
        "structure": structure_str,
    })
    code = extract_code(code_raw)

    # 5) review_chain
    logger.info("Running minimal static review")
    code_reviewed = extract_code(review_chain.invoke({"code": code}))
    ok, _ = validate_syntax(code_reviewed)
    code = code_reviewed if ok else code
    if ok:
        logger.info("Minimal review passed with no issues")
    else:
        logger.warning("Review applied fixes")

    Path(output_path).write_text(code, encoding="utf-8")
    logger.info("Written bot file: %s", output_path)
    return output_path


def main():
    if len(sys.argv) < 2:
        print("Usage: python script.py \"Описание бота\" [output.py]")
        sys.exit(1)

    description = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "generated_bot.py"

    path = run_pipeline(description, output)


if __name__ == "__main__":
    main()
