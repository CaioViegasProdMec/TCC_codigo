from src.utils.ultralytics_setup import ensure_ultralytics_config_dir


ensure_ultralytics_config_dir()

from ultralytics import YOLO

from .config import CONF_THRESHOLD, DETECTION_DETAILS_EVERY_N_FRAMES, IMG_SIZE, MODEL_PATH, PRINT_DETECTION_DETAILS
from .debug_visualization import draw_detection, save_debug_frame


def load_model():
    print("[Python] Carregando modelo YOLO...", flush=True)
    model = YOLO(MODEL_PATH)
    print("[Python] Modelo carregado!", flush=True)
    return model


def detection_score(detection):
    width = max(0, detection["x2"] - detection["x1"])
    height = max(0, detection["y2"] - detection["y1"])
    area = width * height
    return detection["confidence"] * (1.0 + area / 10000.0)


def build_best_detection(model, frame, frame_count):
    results = model(
        frame,
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        iou=0.7,
        verbose=False,
    )

    boxes = results[0].boxes
    raw_detections = []

    if boxes is None or len(boxes) == 0:
        print_detection_details(frame_count, [], None)
        return None, 0

    raw_count = len(boxes)

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        foot_x = center_x
        foot_y = int(y2)

        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        detection = {
            "track_id": 0,
            "class_id": class_id,
            "class": class_name,
            "confidence": conf,
            "x": center_x,
            "y": center_y,
            "foot_x": foot_x,
            "foot_y": foot_y,
            "x1": int(x1),
            "y1": int(y1),
            "x2": int(x2),
            "y2": int(y2),
        }
        raw_detections.append(detection)

    raw_detections.sort(key=detection_score, reverse=True)
    selected_detection = raw_detections[0]

    print_detection_details(frame_count, raw_detections, selected_detection)

    save_debug_frame(frame, frame_count, raw_detections, selected_detection)

    draw_detection(
        frame,
        selected_detection,
        (0, 255, 0),
        f"{selected_detection['class']} {selected_detection['confidence']:.2f}",
        2,
    )

    return selected_detection, raw_count


def print_detection_details(frame_count, raw_detections, selected_detection):
    if not PRINT_DETECTION_DETAILS:
        return
    if frame_count % DETECTION_DETAILS_EVERY_N_FRAMES != 0:
        return

    print(f"[Frame {frame_count}] Objetos detectados pelo YOLO: {len(raw_detections)}", flush=True)

    if not raw_detections:
        print(f"[Frame {frame_count}] Nenhuma bounding box acima do limiar de confianca.", flush=True)
        return

    selected_key = None
    if selected_detection is not None:
        selected_key = (
            selected_detection["x1"],
            selected_detection["y1"],
            selected_detection["x2"],
            selected_detection["y2"],
        )

    for index, detection in enumerate(raw_detections, start=1):
        key = (detection["x1"], detection["y1"], detection["x2"], detection["y2"])
        selected_marker = "selecionada" if key == selected_key else "ignorada"
        width = detection["x2"] - detection["x1"]
        height = detection["y2"] - detection["y1"]

        print(
            f"  box {index}: {selected_marker} | "
            f"classe={detection['class']} | conf={detection['confidence']:.2f} | "
            f"centro=({detection['x']},{detection['y']}) | "
            f"base=({detection['foot_x']},{detection['foot_y']}) | "
            f"bbox=({detection['x1']},{detection['y1']},{detection['x2']},{detection['y2']}) | "
            f"size={width}x{height}",
            flush=True,
        )
