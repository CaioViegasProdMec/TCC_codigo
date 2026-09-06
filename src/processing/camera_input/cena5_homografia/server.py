import socket
import time

import cv2
import numpy as np

from .config import (
    LISTEN_IP,
    LISTEN_PORT,
    PRINT_EVERY_FRAME,
    SEND_EMPTY_FRAMES,
    SHOW_OPENCV_WINDOW,
    SOCKET_TIMEOUT_SECONDS,
    UNITY_IP,
    UNITY_PORT,
)
from .debug_visualization import ensure_debug_dir
from .detector import build_best_detection, load_model
from .homography import build_homography, print_homography_summary
from .network import create_udp_socket, receive_frame_packet, send_detection


def handle_connection(conn, addr, udp_sock):
    conn.settimeout(SOCKET_TIMEOUT_SECONDS)

    print(f"[Python] Conexao aceita de {addr}", flush=True)
    model = load_model()
    homography_matrix, homography_status = build_homography()
    print_homography_summary(homography_matrix, homography_status)
    print("[Python] Modo: Cena 5 homografia, uma camera, um cubo", flush=True)
    ensure_debug_dir()

    frame_count = 0
    start_time = time.time()

    while True:
        frame_metadata, jpg_bytes = receive_frame_packet(conn)
        if jpg_bytes is None:
            print("[Python] Conexao encerrada pelo Unity.", flush=True)
            break

        process_start_time = time.time()
        frame = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue

        frame_count += 1
        elapsed_time = time.time() - start_time
        frame_h, frame_w = frame.shape[:2]

        if PRINT_EVERY_FRAME:
            capture_sequence = frame_metadata.get("capture_sequence", -1) if frame_metadata else -1
            print(
                f"[Frame {frame_count}] Frame recebido do Unity | "
                f"capture_sequence={capture_sequence} | t={elapsed_time:.2f}s | Frame: {frame_w}x{frame_h}",
                flush=True,
            )

        detection, raw_count = build_best_detection(model, frame, frame_count, homography_matrix)
        python_process_time_s = time.time() - process_start_time

        if detection is not None or SEND_EMPTY_FRAMES:
            send_detection(
                udp_sock,
                UNITY_IP,
                UNITY_PORT,
                detection,
                frame_count,
                elapsed_time,
                frame_w,
                frame_h,
                raw_count,
                frame_metadata,
                python_process_time_s,
            )

        if SHOW_OPENCV_WINDOW:
            cv2.imshow("YOLO Unity Camera - Cena 5 Homografia", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[Python] Tecla q detectada. Encerrando programa...", flush=True)
                return False

    return True


def main():
    udp_sock = create_udp_socket()
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((LISTEN_IP, LISTEN_PORT))
    server.listen(1)
    server.settimeout(SOCKET_TIMEOUT_SECONDS)

    print(f"[Python] Aguardando Unity na porta TCP {LISTEN_PORT}...", flush=True)
    print("[Python] Rode este script antes de dar Play no Unity.", flush=True)
    print("[Python] Pressione Ctrl+C no terminal ou q na janela OpenCV para encerrar.", flush=True)

    try:
        while True:
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue

            try:
                keep_running = handle_connection(conn, addr, udp_sock)
            finally:
                conn.close()
                cv2.destroyAllWindows()
                print("[Python] Conexao finalizada.", flush=True)

            if not keep_running:
                break

            print("[Python] Aguardando nova conexao...", flush=True)
    except KeyboardInterrupt:
        print("\n[Python] Ctrl+C detectado. Encerrando servidor...", flush=True)
    finally:
        server.close()
        udp_sock.close()
        cv2.destroyAllWindows()
        print("[Python] Programa encerrado.", flush=True)
