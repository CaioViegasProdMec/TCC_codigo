import cv2
from ultralytics import YOLO
import socket
import json
import sys
import os
import time


# ============================================
# CONFIGURACOES
# ============================================
UNITY_IP = "127.0.0.1"
UNITY_PORT = 6000
CONF_THRESHOLD = 0.25
MODEL_PATH = "models/best.pt"
VIDEO_FOLDER = "videos"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
TRACKER = "bytetrack.yaml"
IMG_SIZE = 640
SEND_EMPTY_FRAMES = True


# ============================================
# SOCKET UDP
# ============================================
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send_detections(detections, frame_id, video_time, frame_w, frame_h):
    data = {
        "frame": frame_id,
        "video_time": video_time,
        "frame_w": frame_w,
        "frame_h": frame_h,
        "detections": detections,
    }

    message = json.dumps(data)
    sock.sendto(message.encode(), (UNITY_IP, UNITY_PORT))

    print(
        f"[Frame {frame_id}] Enviadas {len(detections)} deteccoes | "
        f"Video time: {video_time:.2f}s | Frame: {frame_w}x{frame_h}"
    )


def choose_video_path():
    if len(sys.argv) > 1:
        return sys.argv[1]

    if not os.path.isdir(VIDEO_FOLDER):
        print(f"Pasta base de videos nao encontrada: {VIDEO_FOLDER}")
        sys.exit(1)

    video_folders = sorted(
        os.path.relpath(folder_path, VIDEO_FOLDER)
        for folder_path, _, files in os.walk(VIDEO_FOLDER)
        if any(file.lower().endswith(VIDEO_EXTENSIONS) for file in files)
    )

    if not video_folders:
        print(f"Nenhuma pasta encontrada em '{VIDEO_FOLDER}'.")
        sys.exit(1)

    print("[Python] Escolha a pasta de videos:")
    for i, folder in enumerate(video_folders, start=1):
        print(f"  {i}. {folder}")

    try:
        folder_choice = int(input("Digite o numero da pasta: ")) - 1
        selected_folder = video_folders[folder_choice]
        if folder_choice < 0:
            raise IndexError
    except (ValueError, IndexError):
        print("Escolha de pasta invalida.")
        sys.exit(1)

    selected_folder_path = os.path.join(VIDEO_FOLDER, selected_folder)
    video_files = sorted(
        file
        for file in os.listdir(selected_folder_path)
        if os.path.isfile(os.path.join(selected_folder_path, file))
        and file.lower().endswith(VIDEO_EXTENSIONS)
    )

    if not video_files:
        print(f"Nenhum video encontrado em '{selected_folder_path}'.")
        sys.exit(1)

    print(f"[Python] Escolha um video de '{selected_folder}':")
    for i, file in enumerate(video_files, start=1):
        print(f"  {i}. {file}")

    try:
        video_choice = int(input("Digite o numero do video: ")) - 1
        video_file = video_files[video_choice]
        if video_choice < 0:
            raise IndexError
    except (ValueError, IndexError):
        print("Escolha de video invalida.")
        sys.exit(1)

    return os.path.join(selected_folder_path, video_file)


def color_for_track(track_id):
    palette = [
        (0, 255, 0),
        (255, 128, 0),
        (0, 128, 255),
        (255, 0, 255),
        (0, 255, 255),
        (255, 255, 0),
    ]
    return palette[abs(track_id) % len(palette)]


def main():
    print("[Python] Carregando modelo YOLO...")
    model = YOLO(MODEL_PATH)
    print("[Python] Modelo carregado!")

    video_path = choose_video_path()
    print(f"[Python] Processando video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro ao abrir video: {video_path}")
        sys.exit(1)

    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_delay = 1.0 / fps if fps > 0 else 0.033

    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[Python] FPS do video: {fps:.2f}")
    print(
        f"[Python] Resolucao real do video: {video_w}x{video_h} "
        f"(imgsz={IMG_SIZE} e apenas a inferencia interna)"
    )
    print(f"[Python] Tracker: {TRACKER}")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[Python] Fim do video.")
                break

            frame_count += 1
            video_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            frame_h, frame_w = frame.shape[:2]

            start_proc = time.time()

            results = model.track(
                frame,
                imgsz=IMG_SIZE,
                conf=CONF_THRESHOLD,
                iou=0.7,
                persist=True,
                tracker=TRACKER,
                verbose=False,
            )

            boxes = results[0].boxes
            detections = []

            if boxes is not None and len(boxes) > 0:
                for fallback_id, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]

                    if box.id is not None:
                        track_id = int(box.id[0])
                    else:
                        track_id = fallback_id

                    detection = {
                        "track_id": track_id,
                        "class_id": class_id,
                        "class": class_name,
                        "confidence": conf,
                        "x": center_x,
                        "y": center_y,
                        "x1": int(x1),
                        "y1": int(y1),
                        "x2": int(x2),
                        "y2": int(y2),
                    }
                    detections.append(detection)

                    color = color_for_track(track_id)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                    cv2.putText(
                        frame,
                        f"ID {track_id} | {class_name} {conf:.2f}",
                        (int(x1), max(15, int(y1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

            if detections or SEND_EMPTY_FRAMES:
                send_detections(detections, frame_count, video_time, frame_w, frame_h)

            cv2.imshow("YOLO Multi-Object Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            proc_time = time.time() - start_proc
            sleep_time = max(0, frame_delay - proc_time)
            time.sleep(sleep_time)
    finally:
        cap.release()
        sock.close()
        cv2.destroyAllWindows()
        print("[Python] Processamento finalizado.")


if __name__ == "__main__":
    main()
