import os
import json
import subprocess
from pathlib import Path
from faster_whisper import WhisperModel

# ============================================================
# НАСТРОЙКИ
# ============================================================
MODEL_PATH = r"D:\AI\MODEL\AUDIO\WHISPER\whisper-large-v3-turbo-ct2-int8"
OUTPUT_DIR = Path(r"D:\AI\MODEL\AUDIO\WHISPER\OUT")
INPUT_FILE = r"D:\AI\MODEL\AUDIO\WHISPER\IN\Dumbest Killer Trio Think They Got Away With Murder.mp4"   # <-- укажите путь к вашему файлу

# Язык исходного аудио (None = автоопределение)
LANGUAGE = None          # например: "ru", "en", "es" или None

# Параметры распознавания
BEAM_SIZE = 5
VAD_FILTER = True        # фильтр тишины (убирает галлюцинации на паузах)

# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================
def format_timestamp(seconds: float) -> str:
    """Форматирует секунды в SRT-таймкод: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def save_srt(segments: list, output_path: Path):
    """Сохраняет сегменты в формате SRT."""
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, start=1):
            f.write(f"{i}\n")
            f.write(f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}\n")
            f.write(f"{seg['text'].strip()}\n\n")

    print(f"Всего собрано сегментов: {len(segments)}")
    print(f"Последний сегмент заканчивается на: {segments[-1]['end'] if segments else 'N/A'} секунде")

# ============================================================
# ОСНОВНАЯ ЛОГИКА
# ============================================================
def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Файл не найден: {input_path}")

    # 1. Загрузка локальной модели (без обращения к интернету)
    print(f"Загрузка модели из: {MODEL_PATH}")
    model = WhisperModel(
        MODEL_PATH,
        device="cpu",          # замените на "cuda", если есть GPU
        compute_type="int8"    # должно совпадать с типом конвертации
    )

    # 2. Транскрибация
    print(f"Транскрибация файла: {input_path.name}")
    segments_gen, info = model.transcribe(
        str(input_path),
        language=LANGUAGE,
        beam_size=BEAM_SIZE,
        vad_filter=VAD_FILTER,
    )

    print(f"Определённый язык: {info.language} (вероятность: {info.language_probability:.2f})")
    print(f"Длительность аудио: {info.duration:.2f} сек")

    # Генератор нужно материализовать в список один раз
    segments = []
    for seg in segments_gen:
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text,
        })
        print(f"[{seg.start:.2f}s -> {seg.end:.2f}s] {seg.text.strip()}")

    # 3. Сохранение результатов
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_name = input_path.stem

    # --- TXT: чистый текст ---
    txt_path = OUTPUT_DIR / f"{base_name}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            f.write(seg["text"].strip() + "\n")
    print(f"\nTXT сохранён: {txt_path}")

    # --- SRT: субтитры с таймкодами ---
    srt_path = OUTPUT_DIR / f"{base_name}.srt"
    save_srt(segments, srt_path)
    print(f"SRT сохранён: {srt_path}")

    # --- JSON: полные данные ---
    json_path = OUTPUT_DIR / f"{base_name}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "file": str(input_path),
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "segments": segments,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"JSON сохранён: {json_path}")

    print("\nГотово!")

if __name__ == "__main__":
    main()
