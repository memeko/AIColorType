
import cv2
import numpy as np 
import face_recognition 

import os
import requests

import asyncio
import nest_asyncio
from telebot.async_telebot import AsyncTeleBot
from telebot.types import ReplyKeyboardMarkup, ReplyKeyboardRemove
from telebot import types

kb = ReplyKeyboardMarkup()

tele_token = os.getenv("TELEGRAM_TOKEN")
if not tele_token:
    raise RuntimeError("TELEGRAM_TOKEN is not set")

bot = AsyncTeleBot(tele_token)

users_data = {}

def process_image_from_array(img_np):
    if img_np is None:
        return None, "Не удалось прочитать изображение."

    # 1) Находим лицо
    rgb = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb)

    if not face_locations:
        return None, "Лицо не найдено. Попробуйте другое фото при хорошем освещении."

    # Берём первое лицо
    top, right, bottom, left = face_locations[0]
    face_bgr = img_np[top:bottom, left:right]

    if face_bgr.size == 0:
        return None, "Лицо найдено, но не удалось корректно вырезать область лица."

    # 2) Простая эвристика по HSV (грубо, но будет работать)
    hsv = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    avg_hue = float(np.mean(h))
    avg_sat = float(np.mean(s))

    # 3) Правило классификации (можно улучшать потом)
    if avg_hue < 20 and avg_sat < 60:
        result = "Зимний цветотип"
    elif avg_hue < 35 and avg_sat < 80:
        result = "Весенний цветотип"
    elif avg_hue < 50 and avg_sat >= 80:
        result = "Летний цветотип"
    else:
        result = "Осенний цветотип"

    return img_np, result

@bot.message_handler(commands=['start'])
async def send_welcome(message):
    # Создаем кнопку
    markup = types.ReplyKeyboardMarkup(resize_keyboard=True)
    btn = types.KeyboardButton('Определи мой цветотип')
    markup.add(btn)

    await bot.reply_to(message,
                       'Здравствуйте! Я бот, который поможет тебе определить твой цветотип. \n'
                       'Пожалуйста, отправьте свое **ФОТО** с белым листом бумаги в руках.',
                       reply_markup=markup)

# Обработчик кнопки "Определи мой цветотип"
@bot.message_handler(func=lambda message: message.text == 'Определи мой цветотип')
async def ask_for_photo(message):
    await bot.reply_to(message, "Пожалуйста, прикрепите фотографию к сообщению, чтобы я мог начать анализ.")

# Работаем с присланной фотографией
@bot.message_handler(content_types=['photo'])
async def handle_photo(message):
    await bot.reply_to(message, 'Фото получено! Обработка с помощью ИИ... (это может занять до минуты)')

    try:
        # 1. Скачиваем фото
        file_info = await bot.get_file(message.photo[-1].file_id)
        downloaded_file = await bot.download_file(file_info.file_path)

        # 2. Конвертируем в формат для OpenCV
        nparr = np.frombuffer(downloaded_file, np.uint8)
        img_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # 3. Запускаем анализ
        processed_img, result_text = process_image_from_array(img_np)

        if processed_img is None:
             await bot.reply_to(message, f"Ошибка: {result_text}")
        else:
            # 4. Сохраняем результат для этого пользователя
            users_data[message.chat.id] = result_text

            # 5. Предлагаем узнать про одежду
            markup = types.ReplyKeyboardMarkup(resize_keyboard=True)
            btn = types.KeyboardButton('Какая одежда мне пойдет')
            markup.add(btn)

            await bot.reply_to(message, f"Ваш результат: {result_text}", reply_markup=markup)

    except Exception as e:
        print(e)
        await bot.reply_to(message, 'Что-то пошло не так при обработке фото.')


# Какая одежда мне пойдет
@bot.message_handler(func=lambda message: message.text == 'Какая одежда мне пойдет')
async def clothes_advice(message):
       user_id = message.chat.id

       if user_id not in users_data:
          await bot.reply_to(message, "Сначала отправьте мне фото, чтобы я определил цветотип!")
          return

       result = users_data[user_id]

       if result == 'Зимний цветотип':
            await bot.reply_to(message, 'Вам подойдут холодные, контрастные и насыщенные цвета: черно-белые, ярко-красные, изумрудные и синие.')
       elif result == 'Весенний цветотип':
            await bot.reply_to(message, 'Вам подойдут теплые, яркие и светлые цвета: персиковый, коралловый, светло-зеленый, бирюзовый, кремовый.')
       elif result == 'Летний цветотип':
            await bot.reply_to(message, 'Вам подойдут холодные, мягкие и приглушенные цвета: пастельные, голубоватые, розовые, сиреневые.')
       elif result == 'Осенний цветотип':
            await bot.reply_to(message, 'Вам подойдут теплые, насыщенные глубокие оттенки: терракотовый, оливковый, горчичный, темно-зеленый, коричневый.')
       else:
            await bot.reply_to(message, f'Результат был странным: {result}. Попробуйте другое фото.')

nest_asyncio.apply()

async def main():
      await bot.polling(non_stop=True)

if __name__ == "__main__":
     asyncio.run(main())
