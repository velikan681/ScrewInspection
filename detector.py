from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from utils import draw_text_bgr, get_font, measure_text

BBox = Tuple[int, int, int, int]


class ScrewDefectDetector:
    """Детектор дефектов шурупов: YOLOv8 (если доступно) + эвристики OpenCV."""

    def __init__(self, yolo_model_path: Optional[str] = None, use_yolo: bool = True) -> None:
        self.use_yolo = use_yolo
        self.yolo_model_path = yolo_model_path
        self.yolo_model = None
        self.yolo_names: Dict[int, str] = {}

        if self.use_yolo:
            self._init_yolo()

    def _init_yolo(self) -> None:
        """Пробует подключить YOLOv8. Если не получилось, продолжаем на эвристиках."""
        if not self.yolo_model_path:
            return

        model_path = Path(self.yolo_model_path)
        if not model_path.exists():
            return

        try:
            from ultralytics import YOLO

            self.yolo_model = YOLO(str(model_path))
            names = getattr(self.yolo_model, "names", {})
            if isinstance(names, dict):
                self.yolo_names = names
        except Exception:
            self.yolo_model = None
            self.yolo_names = {}

    def analyze(self, image: np.ndarray) -> Dict[str, Any]:
        """Запускает анализ изображения и возвращает структурированный результат."""
        if image is None or image.size == 0:
            raise ValueError("Пустое изображение не может быть проанализировано.")

        # Если YOLO подключена и отработала успешно, берем ее результат.
        if self.yolo_model is not None:
            yolo_result = self._analyze_with_yolo(image)
            if yolo_result is not None:
                return yolo_result

        # Иначе используем демонстрационную эвристику на OpenCV.
        return self._analyze_with_heuristics(image)

    def _analyze_with_yolo(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """Анализ с помощью YOLOv8; возвращает None, если модель не дала детекций."""
        try:
            predictions = self.yolo_model.predict(image, conf=0.25, verbose=False)
        except Exception:
            return None

        if not predictions:
            return None

        pred = predictions[0]
        boxes = getattr(pred, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None

        annotated = image.copy()
        defect_types: List[str] = []
        defect_boxes: List[Dict[str, Any]] = []
        confidences: List[float] = []

        for box in boxes:
            cls_id = int(box.cls[0]) if box.cls is not None else -1
            conf = float(box.conf[0]) if box.conf is not None else 0.0
            label_raw = self.yolo_names.get(cls_id, str(cls_id))
            defect_label = self._normalize_label(label_raw)

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            confidences.append(conf)

            if defect_label == "good":
                self._draw_box(annotated, (x1, y1, x2, y2), "исправный", (40, 180, 40))
                continue

            defect_types.append(defect_label)
            defect_boxes.append(
                {
                    "label": defect_label,
                    "bbox": (x1, y1, x2, y2),
                    "score": conf,
                }
            )
            self._draw_box(annotated, (x1, y1, x2, y2), f"{defect_label} {conf:.2f}", (0, 0, 255))

        unique_defects = sorted(set(defect_types))
        status = "Дефектный шуруп" if unique_defects else "Исправный шуруп"
        confidence = max(confidences) if confidences else 0.5

        message = "YOLOv8: дефектов не найдено." if not unique_defects else "YOLOv8: обнаружены дефекты."

        return {
            "status": status,
            "defect_types": unique_defects,
            "confidence": float(confidence),
            "method": "yolo",
            "message": message,
            "annotated_image": annotated,
            "defect_boxes": defect_boxes,
        }

    def _normalize_label(self, label: str) -> str:
        """Нормализует название класса модели к списку дефектов проекта."""
        text = str(label).lower().strip()

        good_tokens = ["good", "ok", "normal", "healthy", "исправ", "normal_screw"]
        if any(token in text for token in good_tokens):
            return "good"

        mapping = {
            "повреждение резьбы": ["thread", "rezb", "резьб"],
            "трещины": ["crack", "трещ"],
            "деформация": ["deform", "bend", "warp", "деформ"],
            "сколы": ["chip", "chipping", "скол"],
            "ржавчина": ["rust", "corrosion", "ржав"],
            "дефект головки шурупа": ["head", "slot", "голов"],
        }

        for defect_name, tokens in mapping.items():
            if any(token in text for token in tokens):
                return defect_name

        # Если класс неизвестен, считаем его потенциальным дефектом.
        return f"неизвестный дефект ({label})"

    def _analyze_with_heuristics(self, image: np.ndarray) -> Dict[str, Any]:
        """Демонстрационный анализ дефектов на основе классических методов OpenCV."""
        contour, bbox, full_mask = self._detect_screw(image)
        annotated = image.copy()

        if contour is None or bbox is None or full_mask is None:
            draw_text_bgr(annotated, "Шуруп не обнаружен", (20, 25), font_size=22, color=(0, 0, 255))
            return {
                "status": "Дефектный шуруп",
                "defect_types": ["Шуруп не обнаружен"],
                "confidence": 0.65,
                "method": "heuristic",
                "message": "Не удалось надежно выделить объект шурупа на изображении.",
                "annotated_image": annotated,
                "defect_boxes": [],
            }

        x, y, w, h = bbox
        roi = image[y : y + h, x : x + w]
        roi_mask = full_mask[y : y + h, x : x + w]

        # Базовая рамка вокруг найденного объекта.
        self._draw_box(annotated, (x, y, x + w, y + h), "шуруп", (0, 200, 0))

        orientation = "horizontal" if w >= h else "vertical"
        head_side = self._estimate_head_side(roi_mask, orientation)
        head_rect, shaft_rect = self._split_regions(roi.shape[:2], orientation, head_side)

        rust_info = self._detect_rust(roi, roi_mask)
        crack_info = self._detect_cracks(roi, roi_mask)
        chip_info = self._detect_chips(roi, roi_mask)
        thread_info = self._detect_thread_damage(roi_mask, orientation, shaft_rect)
        deform_info = self._detect_deformation(contour, bbox)
        head_info = self._detect_head_defect(roi_mask, head_rect)

        thresholds = {
            "ржавчина": 0.020,
            "трещины": 0.010,
            "сколы": 0.008,
            "повреждение резьбы": 0.180,
            "деформация": 0.250,
            "дефект головки шурупа": 0.250,
        }

        all_scores = {
            "ржавчина": rust_info["score"],
            "трещины": crack_info["score"],
            "сколы": chip_info["score"],
            "повреждение резьбы": thread_info["score"],
            "деформация": deform_info["score"],
            "дефект головки шурупа": head_info["score"],
        }

        defect_types: List[str] = []
        defect_boxes: List[Dict[str, Any]] = []

        for defect_name, score in all_scores.items():
            if score < thresholds[defect_name]:
                continue

            defect_types.append(defect_name)

            # Для каждого дефекта берем связанные области и переносим их в координаты исходного изображения.
            local_boxes: List[BBox] = []
            if defect_name == "ржавчина":
                local_boxes = rust_info["boxes"]
            elif defect_name == "трещины":
                local_boxes = crack_info["boxes"]
            elif defect_name == "сколы":
                local_boxes = chip_info["boxes"]
            elif defect_name == "повреждение резьбы":
                local_boxes = [thread_info["box"]]
            elif defect_name == "дефект головки шурупа":
                local_boxes = [head_info["box"]]
            elif defect_name == "деформация":
                local_boxes = [(0, 0, w, h)]

            if not local_boxes:
                local_boxes = [(0, 0, w, h)]

            for lx1, ly1, lx2, ly2 in local_boxes:
                ax1, ay1 = x + lx1, y + ly1
                ax2, ay2 = x + lx2, y + ly2

                self._draw_box(
                    annotated,
                    (ax1, ay1, ax2, ay2),
                    f"{defect_name} {score:.2f}",
                    (0, 0, 255),
                )
                defect_boxes.append(
                    {
                        "label": defect_name,
                        "bbox": (ax1, ay1, ax2, ay2),
                        "score": float(score),
                    }
                )

        unique_defects = sorted(set(defect_types))
        max_score = max(all_scores.values()) if all_scores else 0.0

        if unique_defects:
            status = "Дефектный шуруп"
            confidence = min(0.99, 0.55 + max_score * 0.5)
            message = "Эвристический анализ: обнаружены признаки дефектов."
        else:
            status = "Исправный шуруп"
            confidence = max(0.50, 1.0 - max_score)
            message = "Эвристический анализ: выраженных дефектов не найдено."

        return {
            "status": status,
            "defect_types": unique_defects,
            "confidence": float(confidence),
            "method": "heuristic",
            "message": message,
            "annotated_image": annotated,
            "defect_boxes": defect_boxes,
            "scores": all_scores,
        }

    def _detect_screw(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        """Ищет контур шурупа на изображении и возвращает маску объекта."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        candidates = [otsu, cv2.bitwise_not(otsu)]

        img_area = gray.shape[0] * gray.shape[1]
        min_area = max(400, int(img_area * 0.01))

        best_contour = None
        best_bbox = None
        best_score = -1.0

        for cand in candidates:
            cleaned = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                if w < 8 or h < 8:
                    continue

                elongation = max(w, h) / max(min(w, h), 1)
                extent = area / (w * h + 1e-6)

                # Оценка: площадь + вытянутость + плотность формы.
                score = (area / img_area) * 0.65 + min(elongation, 6.0) * 0.25 + extent * 0.10

                if score > best_score:
                    best_score = score
                    best_contour = contour
                    best_bbox = (x, y, w, h)

        # Резервный путь: контуры по границам Canny, если сегментация Otsu не сработала.
        if best_contour is None:
            edges = cv2.Canny(blur, 60, 160)
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if contours:
                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)
                if area >= min_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    best_contour = contour
                    best_bbox = (x, y, w, h)

        if best_contour is None or best_bbox is None:
            return None, None, None

        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [best_contour], -1, 255, thickness=cv2.FILLED)
        return best_contour, best_bbox, mask

    def _estimate_head_side(self, roi_mask: np.ndarray, orientation: str) -> str:
        """Оценивает, с какой стороны у шурупа головка (left/right или top/bottom)."""
        if orientation == "horizontal":
            profile = (roi_mask > 0).sum(axis=0).astype(np.float32)
            n = max(3, int(0.2 * len(profile)))
            left_score = float(profile[:n].mean())
            right_score = float(profile[-n:].mean())
            return "left" if left_score >= right_score else "right"

        profile = (roi_mask > 0).sum(axis=1).astype(np.float32)
        n = max(3, int(0.2 * len(profile)))
        top_score = float(profile[:n].mean())
        bottom_score = float(profile[-n:].mean())
        return "top" if top_score >= bottom_score else "bottom"

    def _split_regions(self, roi_shape: Tuple[int, int], orientation: str, head_side: str) -> Tuple[BBox, BBox]:
        """Делит ROI на область головки и область резьбы."""
        h, w = roi_shape

        if orientation == "horizontal":
            head_len = max(12, int(w * 0.28))
            if head_side == "left":
                head_rect = (0, 0, head_len, h)
                shaft_rect = (head_len, 0, w, h)
            else:
                head_rect = (w - head_len, 0, w, h)
                shaft_rect = (0, 0, w - head_len, h)
            return head_rect, shaft_rect

        head_len = max(12, int(h * 0.28))
        if head_side == "top":
            head_rect = (0, 0, w, head_len)
            shaft_rect = (0, head_len, w, h)
        else:
            head_rect = (0, h - head_len, w, h)
            shaft_rect = (0, 0, w, h - head_len)

        return head_rect, shaft_rect

    def _detect_rust(self, roi: np.ndarray, roi_mask: np.ndarray) -> Dict[str, Any]:
        """Ищет ржавчину по характерным коричнево-оранжевым оттенкам в HSV."""
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        mask1 = cv2.inRange(hsv, np.array([5, 45, 30]), np.array([25, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([0, 60, 20]), np.array([10, 255, 180]))
        rust_mask = cv2.bitwise_or(mask1, mask2)

        rust_mask = cv2.bitwise_and(rust_mask, roi_mask)
        rust_mask = cv2.morphologyEx(rust_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        rust_mask = cv2.morphologyEx(rust_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)

        screw_area = max(1, int(cv2.countNonZero(roi_mask)))
        rust_area = int(cv2.countNonZero(rust_mask))
        score = rust_area / screw_area

        boxes = self._components_to_boxes(rust_mask, min_area=max(12, int(screw_area * 0.004)))
        return {"score": float(score), "boxes": boxes}

    def _detect_cracks(self, roi: np.ndarray, roi_mask: np.ndarray) -> Dict[str, Any]:
        """Ищет тонкие вытянутые темные структуры, похожие на трещины."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)

        blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
        _, crack_mask = cv2.threshold(blackhat, 25, 255, cv2.THRESH_BINARY)
        crack_mask = cv2.bitwise_and(crack_mask, roi_mask)
        crack_mask = cv2.morphologyEx(crack_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(crack_mask, connectivity=8)
        screw_area = max(1, int(cv2.countNonZero(roi_mask)))

        selected_boxes: List[BBox] = []
        selected_area = 0

        for idx in range(1, num_labels):
            x, y, w, h, area = stats[idx]
            if area < 10:
                continue

            elongation = max(w, h) / max(min(w, h), 1)
            if elongation < 2.0:
                continue

            # Слишком большие области обычно относятся к тени/фоновой ошибке.
            if area > screw_area * 0.10:
                continue

            selected_area += int(area)
            selected_boxes.append((x, y, x + w, y + h))

        score = selected_area / screw_area
        return {"score": float(score), "boxes": selected_boxes}

    def _detect_chips(self, roi: np.ndarray, roi_mask: np.ndarray) -> Dict[str, Any]:
        """Ищет мелкие сколы по границе контура шурупа."""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)

        lap = cv2.Laplacian(blur, cv2.CV_64F)
        lap_abs = cv2.convertScaleAbs(lap)
        _, chip_candidates = cv2.threshold(lap_abs, 40, 255, cv2.THRESH_BINARY)

        # Берем только узкую полоску рядом с контуром шурупа.
        outer = cv2.dilate(roi_mask, np.ones((5, 5), np.uint8), iterations=1)
        inner = cv2.erode(roi_mask, np.ones((5, 5), np.uint8), iterations=1)
        border_band = cv2.subtract(outer, inner)

        chip_mask = cv2.bitwise_and(chip_candidates, border_band)
        chip_mask = cv2.morphologyEx(chip_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(chip_mask, connectivity=8)
        screw_area = max(1, int(cv2.countNonZero(roi_mask)))

        selected_boxes: List[BBox] = []
        selected_area = 0

        for idx in range(1, num_labels):
            x, y, w, h, area = stats[idx]
            if area < 8:
                continue
            if area > screw_area * 0.03:
                continue

            elongation = max(w, h) / max(min(w, h), 1)
            if elongation > 2.7:
                continue

            selected_area += int(area)
            selected_boxes.append((x, y, x + w, y + h))

        score = selected_area / screw_area
        return {"score": float(score), "boxes": selected_boxes}

    def _detect_thread_damage(self, roi_mask: np.ndarray, orientation: str, shaft_rect: BBox) -> Dict[str, Any]:
        """Оценивает повреждение резьбы по неровности толщины профиля в области стержня."""
        sx1, sy1, sx2, sy2 = shaft_rect
        shaft = roi_mask[sy1:sy2, sx1:sx2]

        if shaft.size == 0:
            return {"score": 0.0, "box": shaft_rect}

        profile_values: List[float] = []

        if orientation == "horizontal":
            for xi in range(shaft.shape[1]):
                ys = np.where(shaft[:, xi] > 0)[0]
                if ys.size < 3:
                    continue
                profile_values.append(float(ys.max() - ys.min() + 1))
        else:
            for yi in range(shaft.shape[0]):
                xs = np.where(shaft[yi, :] > 0)[0]
                if xs.size < 3:
                    continue
                profile_values.append(float(xs.max() - xs.min() + 1))

        if len(profile_values) < 20:
            return {"score": 0.0, "box": shaft_rect}

        arr = np.array(profile_values, dtype=np.float32)

        # Скользящее среднее сглаживает профиль, а отклонения от него показывают дефекты.
        window = max(5, int(len(arr) * 0.08))
        if window % 2 == 0:
            window += 1

        kernel = np.ones(window, dtype=np.float32) / float(window)
        smooth = np.convolve(arr, kernel, mode="same")

        irregularity = float(np.mean(np.abs(arr - smooth)) / (np.mean(arr) + 1e-6))
        score = min(1.0, irregularity * 3.0)

        return {"score": float(score), "box": shaft_rect}

    def _detect_deformation(self, contour: np.ndarray, bbox: Tuple[int, int, int, int]) -> Dict[str, Any]:
        """Оценивает общую деформацию формы по выпуклости и заполненности контура."""
        area = float(cv2.contourArea(contour))
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull)) if hull is not None else 1.0

        x, y, w, h = bbox
        rect_area = float(w * h)

        solidity = area / (hull_area + 1e-6)
        fill_ratio = area / (rect_area + 1e-6)

        score = max(0.0, 0.93 - solidity) + max(0.0, 0.42 - fill_ratio)
        score = min(1.0, score * 1.5)

        return {"score": float(score)}

    def _detect_head_defect(self, roi_mask: np.ndarray, head_rect: BBox) -> Dict[str, Any]:
        """Проверяет область головки шурупа на аномальную форму."""
        hx1, hy1, hx2, hy2 = head_rect
        head_mask = roi_mask[hy1:hy2, hx1:hx2]

        if head_mask.size == 0:
            return {"score": 0.0, "box": head_rect}

        contours, _ = cv2.findContours(head_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"score": 0.9, "box": head_rect}

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))

        if perimeter <= 0.0:
            return {"score": 0.8, "box": head_rect}

        circularity = (4.0 * np.pi * area) / (perimeter * perimeter + 1e-6)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull)) if hull is not None else 1.0
        solidity = area / (hull_area + 1e-6)

        head_area = max(1.0, float(head_mask.shape[0] * head_mask.shape[1]))
        area_ratio = area / head_area

        score = max(0.0, 0.55 - circularity) + max(0.0, 0.85 - solidity) + max(0.0, 0.18 - area_ratio)
        score = min(1.0, score * 1.8)

        return {"score": float(score), "box": head_rect}

    def _components_to_boxes(
        self,
        mask: np.ndarray,
        min_area: int,
        max_area: Optional[int] = None,
    ) -> List[BBox]:
        """Преобразует бинарную маску в список ограничивающих прямоугольников."""
        boxes: List[BBox] = []
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        for idx in range(1, num_labels):
            x, y, w, h, area = stats[idx]
            if area < min_area:
                continue
            if max_area is not None and area > max_area:
                continue
            boxes.append((int(x), int(y), int(x + w), int(y + h)))

        return boxes

    def _draw_box(self, image: np.ndarray, bbox: BBox, label: str, color: Tuple[int, int, int]) -> None:
        """Рисует рамку и подпись на изображении."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = image.shape[:2]

        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        if not label:
            return

        text = label[:38]
        font = get_font(16)
        text_w, text_h = measure_text(text, font)
        baseline = 4

        text_x = x1
        text_y = y1 - 8

        if text_y - text_h < 0:
            text_y = min(h - 5, y1 + text_h + 8)

        cv2.rectangle(
            image,
            (text_x, text_y - text_h - baseline),
            (text_x + text_w + 4, text_y + baseline),
            color,
            thickness=-1,
        )
        draw_text_bgr(image, text, (text_x + 2, text_y - text_h - 2 + baseline), font_size=16, color=(255, 255, 255))
