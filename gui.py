from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from database import InspectionDatabase
from detector import ScrewDefectDetector
from utils import create_placeholder, cv_to_tk_image, format_diagnostic_text, load_image


class ScrewInspectionApp:
    """GUI-приложение для проверки шурупов на дефекты."""

    def __init__(self, yolo_model_path: Optional[str] = None, use_yolo: bool = True) -> None:
        self.root = tk.Tk()
        self.root.title("Контроль качества шурупов")
        self.root.geometry("1180x760")
        self.root.minsize(980, 680)

        # Инициализируем детектор и базу данных один раз на весь жизненный цикл приложения.
        self.detector = ScrewDefectDetector(yolo_model_path=yolo_model_path, use_yolo=use_yolo)
        self.database = InspectionDatabase("inspection_results.db")

        self.current_image = None
        self.current_image_path: Optional[str] = None
        self.last_result = None

        self.original_tk = None
        self.processed_tk = None

        self._build_ui()
        self._show_placeholders()

    def _build_ui(self) -> None:
        """Создает все элементы интерфейса и настраивает привязки кнопок."""
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        controls = ttk.Frame(main_frame)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(controls, text="Загрузить изображение", command=self.load_image_action).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(controls, text="Проверить", command=self.check_image_action).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(controls, text="Сохранить результат", command=self.save_result_action).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(controls, text="Очистить", command=self.clear_action).pack(side=tk.LEFT)

        image_frame = ttk.Frame(main_frame)
        image_frame.pack(fill=tk.BOTH, expand=True)

        left_panel = ttk.LabelFrame(image_frame, text="Исходное изображение", padding=8)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        right_panel = ttk.LabelFrame(image_frame, text="Обработанное изображение", padding=8)
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))

        self.original_label = ttk.Label(left_panel)
        self.original_label.pack(fill=tk.BOTH, expand=True)

        self.processed_label = ttk.Label(right_panel)
        self.processed_label.pack(fill=tk.BOTH, expand=True)

        result_frame = ttk.LabelFrame(main_frame, text="Результат диагностики", padding=8)
        result_frame.pack(fill=tk.X, pady=(8, 0))

        self.result_text = tk.Text(result_frame, height=8, wrap=tk.WORD)
        self.result_text.pack(fill=tk.X)
        self.result_text.configure(state=tk.DISABLED)

        self.status_var = tk.StringVar(value="Готово. Загрузите изображение шурупа.")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, anchor=tk.W)
        status_bar.pack(fill=tk.X, pady=(8, 0))

    def _show_placeholders(self) -> None:
        """Показывает пустые заглушки до загрузки реального изображения."""
        original = create_placeholder(text="Исходное изображение")
        processed = create_placeholder(text="Обработанное изображение")

        self.original_tk = cv_to_tk_image(original)
        self.processed_tk = cv_to_tk_image(processed)

        self.original_label.configure(image=self.original_tk)
        self.processed_label.configure(image=self.processed_tk)

    def _set_result_text(self, text: str) -> None:
        """Обновляет текстовое поле результата безопасно для read-only режима."""
        self.result_text.configure(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, text)
        self.result_text.configure(state=tk.DISABLED)

    def load_image_action(self) -> None:
        """Выбирает изображение с диска и показывает его в левой панели."""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Все файлы", "*.*")],
        )

        if not file_path:
            return

        try:
            image = load_image(file_path)
            self.current_image = image
            self.current_image_path = str(Path(file_path))
            self.last_result = None

            self.original_tk = cv_to_tk_image(self.current_image)
            self.original_label.configure(image=self.original_tk)

            # В правой панели до анализа показываем копию исходного изображения.
            self.processed_tk = cv_to_tk_image(self.current_image)
            self.processed_label.configure(image=self.processed_tk)

            self._set_result_text(f"Изображение загружено:\n{self.current_image_path}\nНажмите 'Проверить'.")
            self.status_var.set("Изображение загружено. Готово к анализу.")

        except Exception as exc:
            messagebox.showerror("Ошибка загрузки", str(exc))
            self.status_var.set("Ошибка загрузки изображения.")

    def check_image_action(self) -> None:
        """Запускает алгоритм анализа дефектов для текущего изображения."""
        if self.current_image is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение шурупа.")
            return

        try:
            result = self.detector.analyze(self.current_image)
            self.last_result = result

            annotated = result.get("annotated_image")
            if annotated is None:
                raise RuntimeError("Детектор не вернул обработанное изображение.")

            self.processed_tk = cv_to_tk_image(annotated)
            self.processed_label.configure(image=self.processed_tk)

            summary = format_diagnostic_text(result, image_path=self.current_image_path)
            self._set_result_text(summary)
            self.status_var.set(f"Анализ завершен: {result.get('status', 'Нет данных')}")

        except Exception as exc:
            messagebox.showerror("Ошибка анализа", str(exc))
            self.status_var.set("Ошибка во время анализа изображения.")

    def save_result_action(self) -> None:
        """Сохраняет последний результат анализа в SQLite."""
        if self.last_result is None:
            messagebox.showwarning("Нет результата", "Сначала выполните проверку изображения.")
            return

        image_path = self.current_image_path or "in_memory"

        try:
            row_id = self.database.save_result(image_path=image_path, result=self.last_result)
            self.status_var.set(f"Результат сохранен в БД (ID={row_id}).")
            messagebox.showinfo("Сохранено", f"Результат успешно сохранен. ID записи: {row_id}")
        except Exception as exc:
            messagebox.showerror("Ошибка БД", str(exc))
            self.status_var.set("Ошибка сохранения результата в БД.")

    def clear_action(self) -> None:
        """Сбрасывает интерфейс к начальному состоянию."""
        self.current_image = None
        self.current_image_path = None
        self.last_result = None
        self._show_placeholders()
        self._set_result_text("")
        self.status_var.set("Очищено. Загрузите новое изображение.")

    def run(self) -> None:
        """Запускает главный цикл Tkinter."""
        self.root.mainloop()
