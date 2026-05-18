from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from database import InspectionDatabase
from detector import ScrewDefectDetector
from gui import ScrewInspectionApp
from utils import format_diagnostic_text, load_image




def resolve_model_path(cli_model_path: str | None) -> str | None:
    """Resolve model path from CLI argument or local best.pt near app."""
    if cli_model_path:
        candidate = Path(cli_model_path).expanduser()
        if candidate.exists():
            return str(candidate)
        return cli_model_path

    candidates: list[Path] = []

    # Running as plain script (python main.py)
    candidates.append(Path(__file__).resolve().parent / "best.pt")

    # Running as packaged executable
    if getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "best.pt")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "best.pt")

    # Fallback: current working directory
    candidates.append(Path.cwd() / "best.pt")

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None

def run_cli(args: argparse.Namespace) -> None:
    """Консольный тестовый запуск: анализ одного изображения без GUI."""
    image = load_image(args.image)
    model_path = resolve_model_path(args.model)
    detector = ScrewDefectDetector(yolo_model_path=model_path, use_yolo=not args.no_yolo)
    result = detector.analyze(image)

    print("=" * 48)
    print(format_diagnostic_text(result, image_path=args.image))
    print("=" * 48)

    if args.output:
        ok = cv2.imwrite(args.output, result["annotated_image"])
        if ok:
            print(f"Аннотированное изображение сохранено: {args.output}")
        else:
            print("Не удалось сохранить аннотированное изображение.")

    if args.save:
        db = InspectionDatabase(args.db)
        row_id = db.save_result(args.image, result)
        print(f"Результат сохранен в SQLite ({args.db}), ID={row_id}")


def parse_args() -> argparse.Namespace:
    """Читает аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Инструмент обнаружения дефектов шурупов (GUI + OpenCV/YOLO)."
    )

    parser.add_argument("--image", type=str, help="Путь к изображению для CLI-анализа")
    parser.add_argument("--model", type=str, default=None, help="Путь к YOLOv8 модели (.pt)")
    parser.add_argument("--no-yolo", action="store_true", help="Отключить YOLO и использовать только эвристики")
    parser.add_argument("--save", action="store_true", help="Сохранить CLI-результат в SQLite")
    parser.add_argument("--db", type=str, default="inspection_results.db", help="Путь к SQLite базе данных")
    parser.add_argument("--output", type=str, default=None, help="Куда сохранить аннотированное изображение")

    return parser.parse_args()


def main() -> None:
    """Точка входа: CLI режим при наличии --image, иначе GUI."""
    args = parse_args()

    if args.image:
        run_cli(args)
        return

    model_path = resolve_model_path(args.model)
    app = ScrewInspectionApp(yolo_model_path=model_path, use_yolo=not args.no_yolo)
    app.run()


if __name__ == "__main__":
    main()
