import os
from ctranslate2.converters import TransformersConverter

# 1. Отключаем обращения к интернету (аналог set TRANSFORMERS_OFFLINE=1)
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 2. Пути к вашей модели и папке для результата
model_path = r"D:\AI\MODEL\AUDIO\WHISPER\whisper-large-v3-turbo"
output_dir = r"D:\AI\MODEL\AUDIO\WHISPER\whisper-large-v3-turbo-ct2-fp16"

# 3. Создаём конвертер и запускаем конвертацию
converter = TransformersConverter(model_path)
converter.convert(
    output_dir,
    quantization="float16", #float16  int8
    force=True  # перезаписать папку, если она уже существует
)

print(f"Готово! Модель сохранена в: {output_dir}")
