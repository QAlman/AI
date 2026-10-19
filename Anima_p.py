import os
import torch
from diffusers import StableDiffusionXLPipeline
from datetime import datetime
import logging
from compel import Compel, ReturnedEmbeddingsType
from compel import CompelForSDXL
from diffusers import DPMSolverMultistepScheduler
from diffusers import EDMDPMSolverMultistepScheduler

import numpy as np
import random

# 1. Получаем текущую дату и время
start_time = datetime.now()

# Проверяем видеокарту
if not torch.cuda.is_available():
    raise RuntimeError("PyTorch не видит видеокарту NVIDIA!")

# ФУНКЦИЯ ДЛЯ БЕЗОПАСНОГО ЧТЕНИЯ ТЕКСТОВЫХ ФАЙЛОВ
def read_prompt_file(file_path, default_text=""):
    if not os.path.exists(file_path):
        print(f"Предупреждение: Файл {file_path} не найден. Используется промпт по умолчанию.")
        return default_text

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    clean_lines = []
    for line in lines:
        # Убираем пробелы по краям строки и знаки переноса
        stripped = line.strip()
        if stripped:  # Если строка не пустая, убираем внутренние двойные пробелы
            clean_line = " ".join(stripped.split())
            clean_lines.append(clean_line)

    # Объединяем строки обратно, сохраняя структуру абзацев через запятую или перенос
    # Для ИИ-моделей идеален стык через запятую с пробелом или обычный перенос '\n'
    return ", ".join(clean_lines)

model_path = r"E:\AI\DATA\un.safetensors"

# 1. Загружаем базовую модель Pony
pipe = StableDiffusionXLPipeline.from_single_file(
    model_path,
    dtype=torch.float16,
    use_safetensors=True
).to("cuda")

if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
    pipe.text_encoder.config.num_hidden_layers = 11

pipe.vae.to(torch.float16)
pipe.enable_attention_slicing()

# 2. ПОДКЛЮЧЕНИЕ LORA (Оставляем структуру)

lora_filename = r"E:\AI\DATA\LORA\1.safetensors"
# lora_filename = "8.safetensors"
#lora_filename = os.path.abspath(lora_filename)
lora_scale = 0.5

# Отключаем падение, если LoRA не загрузилась
lora_loaded = False

try:
    # Загружаем веса
    pipe.load_lora_weights(".", weight_name=lora_filename, adapter_name="my_lora")

    # Проверяем, зарегистрировался ли адаптер в пайплайне
    # (в зависимости от версии diffusers проверяем у pipe, pipe.unet или pipe.transformer)
    available_adapters = getattr(pipe, "get_list_of_active_adapters", lambda: [])()

    # Если метод выше пустой, проверим низкоуровневый PEFT-склад (для новых версий)
    if hasattr(pipe, "peft_config") and "my_lora" in pipe.peft_config:
        lora_loaded = True
    elif "my_lora" in getattr(pipe, "get_active_adapters", lambda: [])():
        lora_loaded = True
    elif available_adapters or any("my_lora" in str(x) for x in [pipe]):
        # На всякий случай делаем допущение, если методы вернули структуру
        lora_loaded = True

    # Если библиотека не выдала явный список, но и не упала,
    # пробуем активировать. Если упадет — уйдет в except.
    pipe.set_adapters(["my_lora"], adapter_weights=[lora_scale])
    lora_loaded = True
    print(f"Успешно подключена LoRA: {lora_filename}")

except Exception as e:
    print(f"Не удалось активировать LoRA ({type(e)}). Сбрасываем веса и генерируем без неё...")
    # Полностью очищаем пайплайн от сломанных/недогруженных адаптеров
    try:
        pipe.unload_lora_weights()
    except:
        pass


# Функция для обхода лимита в 77 токенов

def get_weighted_text_embeddings(pipeline, prompt, negative_prompt):
    # Создаём объект Compel, который умеет работать с длинными промптами
    compel = CompelForSDXL(pipeline)

    # Он сразу возвращает объект с эмбеддингами правильной формы
    conditioning = compel(prompt, negative_prompt=negative_prompt)

    # Извлекаем нужные тензоры
    prompt_embeds = conditioning.embeds
    pooled_prompt_embeds = conditioning.pooled_embeds
    neg_embeds = conditioning.negative_embeds
    neg_pooled = conditioning.negative_pooled_embeds

    return prompt_embeds, pooled_prompt_embeds, neg_embeds, neg_pooled
# =========================================================================
# 3. ЗАГРУЗКА ПРОМПТОВ ИЗ .TXT ФАЙЛОВ
# =========================================================================
# Если файлы не будут найдены, код подставит базовый промпт по умолчанию
default_p = ""
default_n = ""

# Указываем путь к файлу, откуда читать промпт для текущей генерации
#prompt_input_file = r"D:\AI\my_current_prompt.txt"

prompt = read_prompt_file("prompt.txt")
negative_prompt = read_prompt_file("negative_prompt.txt")

print("\n--- Загруженный Положительный Промпт ---")
print(prompt)
print("--- Загруженный Негативный Промпт ---")
print(negative_prompt, "\n")

# Кодируем длинные промпты из файлов
# prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = get_weighted_text_embeddings(
#     pipe, prompt, negative_prompt)
prompt_embeds, pooled_prompt_embeds, neg_embeds, neg_pooled = get_weighted_text_embeddings(pipe, prompt, negative_prompt)

# 1. Настраиваем сэмплер (эквивалент DPM++ 2M SDE Heun)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True,
    algorithm_type="sde-dpmsolver++",
    solver_type="midpoint",     # ← обязательно midpoint для SDE  heun  midpoint EDMDPMSolverMultistepScheduler  DPMSolverMultistepScheduler
    euler_at_final=False
)

#pipe.scheduler = EDMDPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# 4. Запуск генерации
print("Запуск генерации на видеокарте...")


current_seed = random.randint(0, 4294967295)

# 1. Полная фиксация системного окружения
seed_p=current_seed
random.seed(seed_p)
np.random.seed(seed_p)
torch.manual_seed(seed_p)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed_p)
    # Гарантирует, что алгоритмы CUDA выберут один и тот же путь (может чуть снизить скорость)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


#  2. Создание генератора для пайплайна (ВАЖНО: попробуйте "cpu" если на "cuda" все еще разное!)
generator = torch.Generator(device="cuda").manual_seed(seed_p) #

guidance_scl=3
image = pipe(
    prompt_embeds=prompt_embeds,
    pooled_prompt_embeds=pooled_prompt_embeds,
    negative_prompt_embeds=neg_embeds,
    negative_pooled_prompt_embeds=neg_pooled,
    num_inference_steps=30,
    guidance_scale=guidance_scl,
    width=832,
    height=1216,
    generator=generator
).images[0]
# width = 832,
# height = 1216,
# width=896,
# height=1152,

# image = pipe(
#     prompt_embeds=prompt_embeds,
#     negative_prompt_embeds=negative_prompt_embeds,
#     pooled_prompt_embeds=pooled_prompt_embeds,
#     negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
#     num_inference_steps=30,
#     guidance_scale=7,
#     width=896,
#     height=1152
# ).images[0]



# 2. Форматируем по вашему шаблону: год (%Y) день (%d) месяц (%m) минута (%M)
# Пример вывода: 2026_20_09_12
date_str = start_time.strftime("%Y_%m_%d_%H_%M")

# 5. Сохраняем результат
image.save(rf"D:\AI\IMG\1_{date_str}.png")
print(f"Готово! Изображение успешно сгенерировано и сохранено как 1_{date_str}.png")

# --- ФУНКЦИЯ СОХРАНЕНИЯ ПРОМПТА (Обновленная с именем модели) ---
print("📝 Запись промпта и настроек в текстовый файл...")

# 1. Извлекаем чистое имя файла модели из переменной пути
# Даже если там написано "D:/models/un.safetensors",
# функция вырежет только "un.safetensors"

# model_name_only = os.path.basename(model_path) if 'local_path' in locals() else "Krea 2 Local"

# Если вы используете переменную model_path, замените local_path на model_path:
# model_name_only = os.path.basename(model_path)

prompt_text_name = rf"D:\AI\IMG\1_{date_str}.txt"  # <-- СТРОГО идентичное имя, как у картинки!


with open(prompt_text_name, "w", encoding="utf-8") as f:
    f.write(f"--- ГЕНЕРАЦИЯ ИЗОБРАЖЕНИЯ ---\n")
    f.write(f"Дата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Используемая модель: {model_path}\n") # <-- ДОБАВЛЕНА ЗАПИСЬ НАЗВАНИЯ МОДЕЛИ
    f.write(f"lora_filename: {lora_filename}\n")
    f.write(f"lora_scale: {lora_scale}\n")
    f.write(f"SEED: {seed_p}\n")
    f.write(f"Шагов (guidance_scale): {guidance_scl}\n\n")
    f.write(f"ПРОМПТ:\n{prompt}\n\n")
    f.write(f"НЕГАТИВНЫЙ ПРОМПТ:\n{negative_prompt}\n")
    # f.write(f"Размер после апскейла: {512*scale_factor}x{512*scale_factor}\n")

print(f"📝 Лог промпта и модели сохранен: 1_{date_str}.txt")

# 2. Фиксируем время завершения
end_time = datetime.now()
print("Завершение работы.")

# 3. Считаем разницу
duration = end_time - start_time

# Получаем отдельно минуты и секунды
# (Общее число секунд делим на 60: целое число — минуты, остаток — секунды)
minutes, seconds = divmod(int(duration.total_seconds()), 60)

# 4. Выводим итоговое время работы
print(f"Скрипт отработал {minutes}.мин. {seconds}.сек")


