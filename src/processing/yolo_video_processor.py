import cv2
import numpy as np
from ultralytics import YOLO
import socket
import json
import sys
import os
import time

# ============================================
# CONFIGURAÇÕES
# ============================================

# Porta e IP do Unity (deve ser o mesmo do ShadowReceiver)
UNITY_IP = "127.0.0.1"
UNITY_PORT = 6000

# Limiar de confiança do YOLO
CONF_THRESHOLD = 0.25

# Caminho do modelo (relativo à raiz do projeto)
MODEL_PATH = "models/best.pt"

# Pasta onde estão os vídeos (relativo à raiz)
VIDEO_FOLDER = "videos/raw"

# ============================================
# FUNÇÃO PARA ENVIAR COORDENADAS VIA UDP
# ============================================
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

def send_coordinates(cx, cy, conf, class_name, frame_id):
    data = {
        "x": cx,
        "y": cy,
        "confidence": conf,
        "class": class_name,
        "frame": frame_id
    }
    message = json.dumps(data)
    sock.sendto(message.encode(), (UNITY_IP, UNITY_PORT))
    print(f"[Frame {frame_id}] {class_name} | Centro: ({cx}, {cy}) | Conf: {conf:.2f}")

# ============================================
# CARREGA O MODELO YOLO
# ============================================
print("[Python] Carregando modelo YOLO...")
model = YOLO(MODEL_PATH)
print("[Python] Modelo carregado!")

# ============================================
# OBTÉM O VÍDEO A SER PROCESSADO
# ============================================
if len(sys.argv) > 1:
    video_file = sys.argv[1]
else:
    # Se nenhum argumento for passado, lista os vídeos disponíveis
    print("[Python] Nenhum vídeo especificado. Escolha um:")
    video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    if not video_files:
        print("❌ Nenhum vídeo encontrado em 'videos/raw/'")
        sys.exit(1)
    for i, f in enumerate(video_files):
        print(f"  {i+1}. {f}")
    choice = input("Digite o número do vídeo: ")
    try:
        video_file = video_files[int(choice)-1]
    except:
        print("❌ Escolha inválida.")
        sys.exit(1)

video_path = os.path.join(VIDEO_FOLDER, video_file)
print(f"[Python] Processando vídeo: {video_path}")

# ============================================
# PROCESSAMENTO DO VÍDEO
# ============================================
cap = cv2.VideoCapture(video_path)
frame_count = 0
fps = cap.get(cv2.CAP_PROP_FPS)
print(f"[Python] FPS do vídeo: {fps:.2f}")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("[Python] Fim do vídeo.")
        break

    frame_count += 1

    # Opcional: pular frames para acelerar (ex.: processar a cada 2 frames)
    # if frame_count % 2 != 0:
    #     continue

    # Executa YOLO no frame
    results = model(frame, imgsz=640, conf=CONF_THRESHOLD)

    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:
        # Pega a detecção com maior confiança
        best_box = None
        best_conf = 0
        for box in boxes:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_box = box

        if best_box is not None:
            x1, y1, x2, y2 = best_box.xyxy[0].tolist()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            class_name = model.names[int(best_box.cls[0])]

            # Envia coordenadas via UDP
            send_coordinates(center_x, center_y, best_conf, class_name, frame_count)

            # Desenha bounding box no frame (para visualização)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"{class_name} {best_conf:.2f}", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Mostra o frame processado (opcional)
    cv2.imshow("YOLO Video Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("[Python] Processamento finalizado.")