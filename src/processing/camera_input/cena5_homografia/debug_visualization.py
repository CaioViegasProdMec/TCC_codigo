from datetime import datetime

import cv2

from .config import DEBUG_FRAME_EVERY_N_FRAMES, DEBUG_OUTPUT_DIR, SAVE_DEBUG_FRAMES


current_debug_output_dir = None


def ensure_debug_dir():
    global current_debug_output_dir

    if not SAVE_DEBUG_FRAMES:
        return

    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    current_debug_output_dir = DEBUG_OUTPUT_DIR / run_name
    current_debug_output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Python] Frames debug desta execucao: {current_debug_output_dir}", flush=True)


def draw_detection(frame, detection, color, label, thickness=2):
    x1 = detection["x1"]
    y1 = detection["y1"]
    x2 = detection["x2"]
    y2 = detection["y2"]
    center_x = detection["x"]
    center_y = detection["y"]
    foot_x = detection["foot_x"]
    foot_y = detection["foot_y"]

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.circle(frame, (center_x, center_y), 4, color, -1)
    cv2.circle(frame, (foot_x, foot_y), 5, (0, 0, 255), -1)
    cv2.putText(
        frame,
        label,
        (x1, max(15, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        2,
    )


def save_debug_frame(frame, frame_count, raw_detections, selected_detection):
    if not SAVE_DEBUG_FRAMES:
        return
    if frame_count % DEBUG_FRAME_EVERY_N_FRAMES != 0:
        return

    debug_frame = frame.copy()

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
        kept = key == selected_key
        color = (0, 255, 0) if kept else (0, 0, 255)
        label = (
            f"KEEP {detection['confidence']:.2f} XZ=({detection['world_x']:.2f},{detection['world_z']:.2f})"
            if kept
            else f"raw{index} {detection['confidence']:.2f}"
        )
        draw_detection(debug_frame, detection, color, label, 3 if kept else 1)

    output_dir = current_debug_output_dir if current_debug_output_dir is not None else DEBUG_OUTPUT_DIR
    file_path = output_dir / f"frame_{frame_count:05d}_debug.png"
    cv2.imwrite(str(file_path), debug_frame)
    print(f"[Frame {frame_count}] Debug salvo em: {file_path}", flush=True)
