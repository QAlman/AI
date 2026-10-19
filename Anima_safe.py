from pathlib import Path
from datetime import datetime
import os
from stable_diffusion_cpp import StableDiffusion
import random

# 1. Получаем текущую дату и время
start_time = datetime.now()

# 1. Измените на ваши фактические пути к файлам
diffusion_model = r"E:\AI\DATA\"
llm_path = r"E:\AI\DATA\ANIMA\text_encoders\"
vae_path = r"E:\AI\DATA\ANIMA\vae\"
lora_path = r"E:\AI\DATA\ANIMA\lora\"

# --- Функция для чтения текста из файла ---
def read_prompt_file(file_path: str) -> str:
    """Читает текст из файла и возвращает его как строку."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл с промптом не найден: {file_path}")
    # Читаем весь текст, убираем лишние пробелы и переносы строк в начале/конце
    return path.read_text(encoding="utf-8").strip()

# 2. Инициализация
sd = StableDiffusion(
    diffusion_model_path=diffusion_model,
    llm_path=llm_path,
    vae_path=vae_path,
    lora_model_dir=r"E:\AI\DATA\ANIMA\loras",  # <-- Папка с LoRA файлами
)

# --- 1. Читаем промпт из файла ---
prompt_text = read_prompt_file("prompt.txt")

# --- 2. (Опционально) Читаем негативный промпт из другого файла ---
negative_text = read_prompt_file("negative_prompt.txt")
# Или оставляем его жёстко заданным:
#negative_text = "worst quality, low quality"

random_seed = random.randint(0, 4294967295)
cfg_scale = 1.1
sample_steps = 12
current_seed = random_seed
# --- 3. Генерация с использованием прочитанного промпта ---
output = sd.generate_image(
    prompt=prompt_text,               # <-- подставляем текст из файла
    negative_prompt=negative_text,    # <-- сюда можно тоже подставить файл
    width=832,
    height=1216,
    sample_steps= sample_steps,
    cfg_scale=cfg_scale,
    seed=current_seed,
)

# --- 4. Сохранение результата ---
date_str = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
save_path = rf"D:\AI\IMG\pony_{date_str}.png"
output[0].save(save_path)
print(f"Успешно! Изображение сохранено: {save_path}")
# --- ФУНКЦИЯ СОХРАНЕНИЯ ПРОМПТА (Обновленная с именем модели) ---
print("📝 Запись промпта и настроек в текстовый файл...")

# 1. Извлекаем чистое имя файла модели из переменной пути
# Даже если там написано "D:/models/",
# функция вырежет только "un.safetensors"

# model_name_only = os.path.basename(model_path) if 'local_path' in locals() else "Krea 2 Local"

# Если вы используете переменную model_path, замените local_path на model_path:
# model_name_only = os.path.basename(model_path)

prompt_text_name = rf"D:\AI\1_{date_str}.txt"  # <-- СТРОГО идентичное имя, как у картинки!


with open(prompt_text_name, "w", encoding="utf-8") as f:
    f.write(f"--- ГЕНЕРАЦИЯ ИЗОБРАЖЕНИЯ ---\n")
    f.write(f"Дата и время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Используемая модель: {diffusion_model}\n") # <-- ДОБАВЛЕНА ЗАПИСЬ НАЗВАНИЯ МОДЕЛИ
    f.write(f"lora_filename: {llm_path}\n")
    f.write(f"lora_scale: {vae_path}\n")
    f.write(f"SEED: {current_seed}\n")
    f.write(f"ШАГОВ: {sample_steps}\n")
    f.write(f"Scale (guidance_scale): {cfg_scale}\n\n")
    f.write(f"ПРОМПТ:\n{prompt_text}\n\n")
    f.write(f"НЕГАТИВНЫЙ ПРОМПТ:\n{negative_text}\n")
    # f.write(f"Размер после апскейла: {512*scale_factor}x{512*scale_factor}\n")

print(f"📝 Лог промпта и модели сохранен: pony_{date_str}.txt")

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

