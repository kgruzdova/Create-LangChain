import os
import asyncio
from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, F, Router
from aiogram.types import Message
from aiogram.filters import CommandStart, Command
import openai

load_dotenv()

async def generate_article(topic: str, spec: dict) -> str:
    prompt = f"Напиши статью на тему '{topic}' с учетом следующих требований: " \
             f"Тон: дружелюбный, игривый, веселый. " \
             f"Структура: {spec['spec']['sections_count']} секций. " \
             f"Длина статьи: {spec['spec']['word_count']} слов. " \
             f"Ключевые слова: {', '.join(spec['seo_keys']['title_keywords'])}. " \
             f"Избегать тем: {', '.join(spec['content_constraints'])}."
    
    try:
        response = await openai.AsyncOpenAI().chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=spec['spec']['word_count'] * 5  # Примерный расчет токенов
        )
        return response.choices[0].message['content']
    except Exception as e:
        return f"Ошибка при генерации статьи: {str(e)}"

def format_article(raw_text: str) -> list:
    formatted_text = raw_text.replace('**', '').replace('*', '')  # Убираем markdown
    parts = []
    while len(formatted_text) > 4096:
        parts.append(formatted_text[:4096])
        formatted_text = formatted_text[4096:]
    parts.append(formatted_text)
    return parts

router = Router()

@router.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer("Привет! Я бот для генерации статей. Используйте /generate <тема> для начала.")

@router.message(Command("help"))
async def cmd_help(message: Message):
    await message.answer("Команды:\n/start - приветствие\n/help - справка\n/generate <тема> - генерация статьи")

@router.message(Command("generate"))
async def cmd_generate(message: Message):
    topic = message.get_args()
    if topic:
        spec = {
            "spec": {
                "article_type": "гайд",
                "structure_type": "how-to",
                "word_count": 800,
                "sections_count": 5
            },
            "seo_keys": {
                "title_keywords": ["котики", "кошки", "уход за котами"],
                "h2_keywords": ["породы котов", "уход за котиками", "забавные факты о котах"],
                "density_target": 1.5
            },
            "content_constraints": [
                "избегать тем жестокого обращения с животными",
                "не обсуждать питомцев в приютах"
            ]
        }
        raw_article = await generate_article(topic, spec)
        formatted_parts = format_article(raw_article)
        for part in formatted_parts:
            await message.answer(part)
    else:
        await message.answer("Пожалуйста, укажите тему для генерации статьи.")

@router.message(F.text)
async def handle_text(message: Message):
    topic = message.text
    spec = {
        "spec": {
            "article_type": "гайд",
            "structure_type": "how-to",
            "word_count": 800,
            "sections_count": 5
        },
        "seo_keys": {
            "title_keywords": ["котики", "кошки", "уход за котами"],
            "h2_keywords": ["породы котов", "уход за котиками", "забавные факты о котах"],
            "density_target": 1.5
        },
        "content_constraints": [
            "избегать тем жестокого обращения с животными",
            "не обсуждать питомцев в приютах"
        ]
    }
    raw_article = await generate_article(topic, spec)
    formatted_parts = format_article(raw_article)
    for part in formatted_parts:
        await message.answer(part)

async def main() -> None:
    bot = Bot(token=os.getenv('BOT_TOKEN'))
    dp = Dispatcher()
    dp.include_router(router)
    await dp.start_polling(bot)

if __name__ == '__main__':
    asyncio.run(main())