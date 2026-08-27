import json
import socket
import struct


def create_udp_socket():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def recv_exact(conn, n):
    data = b""
    while len(data) < n:
        try:
            chunk = conn.recv(n - len(data))
        except socket.timeout:
            continue

        if not chunk:
            return None
        data += chunk
    return data


def receive_jpg_frame(conn):
    header = recv_exact(conn, 4)
    if header is None:
        return None

    frame_len = struct.unpack("<I", header)[0]
    return recv_exact(conn, frame_len)


def send_detection(udp_sock, unity_ip, unity_port, detection, frame_id, elapsed_time, frame_w, frame_h, raw_count):
    detections = [detection] if detection is not None else []

    data = {
        "frame": frame_id,
        "video_time": elapsed_time,
        "frame_w": frame_w,
        "frame_h": frame_h,
        "detections": detections,
    }

    udp_sock.sendto(json.dumps(data).encode(), (unity_ip, unity_port))
    print(
        f"[Frame {frame_id}] Enviadas {len(detections)} deteccoes | "
        f"brutas={raw_count} | t={elapsed_time:.2f}s | Frame: {frame_w}x{frame_h}",
        flush=True,
    )
