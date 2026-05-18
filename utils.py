from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk


def timestamp_now() -> str:
    """Возвращает текущую дату и время в удобном текстовом формате."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_image(image_path: str) -> np.ndarray:
    """Безопасно загружает изображение даже если путь содержит кириллицу."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {image_path}")

    # cv2.imread иногда ломается на Windows-путях с Unicode, поэтому используем imdecode.
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Не удалось прочитать изображение. Проверьте формат файла.")

    return image


def cv_to_tk_image(image_bgr: np.ndarray, max_size: Tuple[int, int] = (480, 360)) -> ImageTk.PhotoImage:
    """Конвертирует BGR-изображение OpenCV в формат для Tkinter с масштабированием."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Пустое изображение нельзя отобразить в интерфейсе.")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    max_w, max_h = max_size

    # Масштабируем изображение с сохранением пропорций, чтобы уместить в GUI.
    scale = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    if scale < 1.0:
        image_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    pil_img = Image.fromarray(image_rgb)
    return ImageTk.PhotoImage(pil_img)


def create_placeholder(width: int = 480, height: int = 360, text: str = "Нет изображения") -> np.ndarray:
    """Создает простую заглушку для пустых областей предпросмотра."""
    canvas = np.full((height, width, 3), 240, dtype=np.uint8)
    cv2.rectangle(canvas, (10, 10), (width - 10, height - 10), (170, 170, 170), 2)
    draw_text_bgr(canvas, text, (25, height // 2), font_size=20, color=(90, 90, 90))
    return canvas


def format_diagnostic_text(result: dict, image_path: Optional[str] = None) -> str:
    """Формирует человеко-читаемый текст результата анализа."""
    lines = ["Результат диагностики:"]

    if image_path:
        lines.append(f"Файл: {image_path}")

    lines.append(f"Статус: {result.get('status', 'Нет данных')}")

    defect_types = result.get("defect_types", []) or []
    if defect_types:
        lines.append("Типы дефектов: " + ", ".join(defect_types))
    else:
        lines.append("Типы дефектов: не обнаружены")

    confidence = result.get("confidence")
    if confidence is not None:
        lines.append(f"Уверенность: {confidence:.2f}")

    method = result.get("method", "не указан")
    lines.append(f"Метод: {method}")

    message = result.get("message")
    if message:
        lines.append(f"Комментарий: {message}")

    return "\n".join(lines)


def get_font(font_size: int = 16) -> ImageFont.FreeTypeFont:
    """Подбирает шрифт, который поддерживает кириллицу (если доступен)."""
    # Windows стандартный шрифт с кириллицей.
    windows_font = Path("C:/Windows/Fonts/arial.ttf")
    if windows_font.exists():
        return ImageFont.truetype(str(windows_font), font_size)

    # Популярный свободный шрифт (часто доступен в Linux).
    linux_font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if linux_font.exists():
        return ImageFont.truetype(str(linux_font), font_size)

    # Fallback: встроенный шрифт PIL (может не поддерживать кириллицу).
    return ImageFont.load_default()


def measure_text(text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    """Возвращает ширину и высоту текста в пикселях."""
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(text)
        return max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    return font.getsize(text)


def draw_text_bgr(
    image_bgr: np.ndarray,
    text: str,
    org: Tuple[int, int],
    font_size: int = 16,
    color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Рисует текст на BGR-изображении через PIL, чтобы поддерживать кириллицу."""
    if image_bgr is None or image_bgr.size == 0 or not text:
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = get_font(font_size)
    draw.text(org, text, font=font, fill=(color[2], color[1], color[0]))

    image_bgr[:] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
