from pathlib import Path


# Rede
LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 6001
UNITY_IP = "127.0.0.1"
UNITY_PORT = 6000
SOCKET_TIMEOUT_SECONDS = 0.5

# YOLO
CONF_THRESHOLD = 0.30
MODEL_PATH = "outputs/training/yolo26n_synthetic_v001/weights/best.pt"
IMG_SIZE = 640
IOU_THRESHOLD = 0.7

# Captura/visualizacao
SHOW_OPENCV_WINDOW = True
SEND_EMPTY_FRAMES = True

# Ponto da bounding box usado como ponto de contato no plano do chao.
# 0.5 = centro vertical da bbox, 1.0 = base inferior da bbox.
BBOX_POINT_X_RATIO = 0.5
# BBOX_POINT_Y_RATIO = 1.0
# BBOX_POINT_Y_RATIO = 0.9
# BBOX_POINT_Y_RATIO = 0.85
BBOX_POINT_Y_RATIO = 0.5

# Homografia: pares pixel -> mundo Unity no plano do chao.
# Os pixels devem estar na imagem 640x640 recebida pelo Python, com origem no topo-esquerda.

IMAGE_POINTS = [
    [487.6, 182.9],  # P1
    [152.4, 182.9],  # P2
    [152.4, 472.3],  # P3
    [487.6, 472.3],  # P4
]

# Mundo usa X/Z porque Y e a altura. Todos os pontos abaixo estao no chao.
WORLD_POINTS_XZ = [
    [-11, -9],  # P1
    [11, -9 ],  # P2
    [11, 10],   # P3
    [-11, 10],  # P4
]

# Debug
SAVE_DEBUG_FRAMES = True
DEBUG_OUTPUT_DIR = Path("outputs/debug_cena5_homografia")
DEBUG_FRAME_EVERY_N_FRAMES = 10

# Logs de terminal
PRINT_EVERY_FRAME = True
PRINT_DETECTION_DETAILS = True
DETECTION_DETAILS_EVERY_N_FRAMES = 1
