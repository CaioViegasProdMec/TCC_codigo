import cv2
import numpy as np
from ultralytics import YOLO
import socket
import json
import struct
import time


# ============================================
# CONFIGURACOES
# ============================================
LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 6001
UNITY_IP = "127.0.0.1"
UNITY_PORT = 6000
CONF_THRESHOLD = 0.25
MODEL_PATH = "models/best.pt"
TRACKER = "bytetrack.yaml"
IMG_SIZE = 640
SEND_EMPTY_FRAMES = True


# ============================================
# SOCKET UDP DE SAIDA
# ============================================
udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send_detections(detections, frame_id, elapsed_time, frame_w, frame_h):
    data = {
        "frame": frame_id,
        "video_time": elapsed_time,
        "frame_w": frame_w,
        "frame_h": frame_h,
        "detections": detections,
    }

    udp_sock.sendto(json.dumps(data).encode(), (UNITY_IP, UNITY_PORT))
    print(
        f"[Frame {frame_id}] Enviadas {len(detections)} deteccoes | "
        f"t={elapsed_time:.2f}s | Frame: {frame_w}x{frame_h}"
    )


def recv_exact(conn, n):
    data = b""
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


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


def build_detections(model, frame, frame_count):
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

    if boxes is None or len(boxes) == 0:
        return detections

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

    return detections


def handle_connection(conn, addr):
    print(f"[Python] Conexao aceita de {addr}")
    print("[Python] Carregando modelo YOLO...")
    model = YOLO(MODEL_PATH)
    print("[Python] Modelo carregado!")
    print(f"[Python] Tracker: {TRACKER}")

    frame_count = 0
    start_time = time.time()

    while True:
        header = recv_exact(conn, 4)
        if header is None:
            print("[Python] Conexao encerrada pelo Unity.")
            break

        frame_len = struct.unpack("<I", header)[0]
        jpg_bytes = recv_exact(conn, frame_len)
        if jpg_bytes is None:
            print("[Python] Conexao encerrada durante recepcao de um frame.")
            break

        frame = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue

        frame_count += 1
        elapsed_time = time.time() - start_time
        frame_h, frame_w = frame.shape[:2]

        detections = build_detections(model, frame, frame_count)

        if detections or SEND_EMPTY_FRAMES:
            send_detections(detections, frame_count, elapsed_time, frame_w, frame_h)

        cv2.imshow("YOLO Unity Camera Multi-Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((LISTEN_IP, LISTEN_PORT))
    server.listen(1)

    print(f"[Python] Aguardando Unity na porta TCP {LISTEN_PORT}...")
    print("[Python] Rode este script antes de dar Play no Unity.")

    try:
        while True:
            conn, addr = server.accept()
            try:
                handle_connection(conn, addr)
            finally:
                conn.close()
                cv2.destroyAllWindows()
                print("[Python] Conexao finalizada. Aguardando nova conexao...")
    except KeyboardInterrupt:
        print("[Python] Encerrando servidor.")
    finally:
        server.close()
        udp_sock.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
