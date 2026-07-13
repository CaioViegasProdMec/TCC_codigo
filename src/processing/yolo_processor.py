import cv2
import numpy as np
from ultralytics import YOLO
import socket
import json
import os
import time
from pathlib import Path

import sys
import os

# Adiciona a pasta src ao caminho de módulos do Python
src_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # sobe 1 nível: processing/ -> src/
sys.path.insert(0, src_path)

# Agora o Python encontra "utils.config_loader"
from utils.config_loader import load_config

from utils.config_loader import load_config
config = load_config()
SHARED_FOLDER = config['unity']['shared_folder']
model = YOLO(config['yolo']['model_path'])

# ============================================
# CONFIGURAÇÕES
# ============================================
SHARED_FOLDER = r"C:\Users\caiov\Linha_de_Produção\SharedFrames"  # Ajuste para seu caminho
UNITY_IP = "127.0.0.1"
UNITY_PORT = 6000

# Carrega o modelo YOLO (ou seu modelo customizado)
print("[Python] Carregando modelo YOLO...")
model = YOLO(r"C:\Users\caiov\OneDrive\Documentos\TCC_codigo\models\best.pt")  # ou "best.pt" para seu modelo customizado
print("[Python] Modelo carregado!")

# Configura o socket para enviar coordenadas para o Unity
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Cria a pasta compartilhada se não existir
Path(SHARED_FOLDER).mkdir(parents=True, exist_ok=True)

print(f"[Python] Monitorando pasta: {SHARED_FOLDER}")
print(f"[Python] Enviando coordenadas para Unity na porta {UNITY_PORT}")

last_frame_time = 0
frame_count = 0

while True:
    # Verifica se há um novo frame
    frame_path = os.path.join(SHARED_FOLDER, "current_frame.png")
    
    if os.path.exists(frame_path):
        # Verifica se o arquivo foi modificado recentemente (evita ler o mesmo frame várias vezes)
        mod_time = os.path.getmtime(frame_path)
        
        if mod_time > last_frame_time:
            last_frame_time = mod_time
            
            # Lê a imagem
            frame = cv2.imread(frame_path)
            
            if frame is not None:
                frame_count += 1
                start_time = time.time()
                
                # Executa o YOLO no frame
                results = model(frame, imgsz=640)
                
                process_time = (time.time() - start_time) * 1000
                
                # Processa os resultados
                boxes = results[0].boxes
                
                if boxes is not None and len(boxes) > 0:
                    # Pega a primeira detecção (ou a de maior confiança)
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
                        
                        # Prepara os dados para enviar ao Unity
                        data = {
                            "x": center_x,
                            "y": center_y,
                            "confidence": best_conf,
                            "class": class_name,
                            "frame": frame_count,
                            "process_time_ms": process_time
                        }
                        
                        # Envia via UDP
                        message = json.dumps(data)
                        sock.sendto(message.encode(), (UNITY_IP, UNITY_PORT))
                        
                        print(f"[Frame {frame_count}] Detectado: {class_name} | Centro: ({center_x}, {center_y}) | Conf: {best_conf:.2f} | Tempo: {process_time:.1f}ms")
                        
                        # Desenha no frame para debug visual
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                        cv2.putText(frame, f"{class_name} {best_conf:.2f}", (int(x1), int(y1)-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    print(f"[Frame {frame_count}] Nenhum objeto detectado")
                
                # Opcional: salva o frame processado para debug
                debug_path = os.path.join(SHARED_FOLDER, f"debug_frame_{frame_count}.jpg")
                cv2.imwrite(debug_path, frame)
                
                # Aguarda um pouco para não sobrecarregar
                time.sleep(0.01)
    
    time.sleep(0.005)  # Pequena pausa para não consumir CPU desnecessariamente