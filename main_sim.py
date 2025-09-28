import sys, math, time, collections
import numpy as np
import cv2
import mediapipe as mp
import pygame

# ---------- Config ----------
WIN_W, WIN_H = 960, 720
PIVOT = (WIN_W // 2, 120)
L_PIX = 300
G = 9.81
PIX_PER_M = 30
g_eff = G * (L_PIX / PIX_PER_M)
DAMP = 0.02
DT = 1 / 60
PINCH_CLOSE = 0.18
PINCH_OPEN = 0.28
VEL_BUF = 6
SMOOTHING_FACTOR = 0.7  # Nuevo: suavizado para posiciones de mano


# ---------- Utils ----------
def clamp(x, a, b): return max(a, min(b, x))


def vec_len(v): return math.hypot(v[0], v[1])


def to_pygame_coords(x, y): return int(x), int(y)


def exponential_smoothing(new_val, old_val, alpha):
    """Suavizado exponencial para reducir jitter"""
    return alpha * new_val + (1 - alpha) * old_val


def pinch_metric(hand_landmarks, img_w, img_h):
    lm = hand_landmarks

    def pt(i):
        return np.array([(1 - lm[i].x) * img_w, lm[i].y * img_h], dtype=np.float32)

    thumb_tip = pt(4);
    index_tip = pt(8);
    wrist = pt(0);
    middle_mcp = pt(9)
    ref = np.linalg.norm(middle_mcp - wrist) + 1e-6
    d = np.linalg.norm(thumb_tip - index_tip)
    return d / ref


def angle_from_points(pivot, bob):
    u = (bob[0] - pivot[0], bob[1] - pivot[1])
    return math.atan2(u[1], u[0]) - math.pi / 2


def bob_from_angle(pivot, theta, L):
    return (pivot[0] + L * math.sin(theta),
            pivot[1] + L * math.cos(theta))


# ---------- Inicialización ----------
pygame.init()
screen = pygame.display.set_mode((WIN_W, WIN_H))
pygame.display.set_caption("Péndulo interactivo (MediaPipe + OpenCV + Pygame)")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 22)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
if not cap.isOpened():
    print("No se pudo abrir la webcam.")
    sys.exit(1)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# Estado del péndulo
theta = math.radians(20.0)
omega = 0.0
dragging = False
pinch_state = "open"

# buffers
pos_hist = collections.deque(maxlen=VEL_BUF)
time_hist = collections.deque(maxlen=VEL_BUF)

# Suavizado de posición de mano
smoothed_hand_pos = None

# ---------- Loop principal ----------
running = True
acc = 0.0
prev_t = time.perf_counter()

while running:
    now = time.perf_counter()
    acc += now - prev_t
    prev_t = now

    # Eventos
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            running = False

    # Leer frame
    ok, frame_bgr = cap.read()
    if not ok:
        print("Frame de cámara no disponible.")
        break
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h_img, w_img = frame_rgb.shape[:2]

    # Calcular factores de escala/centrado
    sx = WIN_W / w_img
    sy = WIN_H / h_img
    s = min(sx, sy)
    cx = (WIN_W - w_img * s) * 0.5
    cy = (WIN_H - h_img * s) * 0.5

    # MediaPipe
    result = hands.process(frame_rgb)
    hand_point, pinch_val = None, None

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0].landmark


        def get_flipped_point(landmark_idx):
            x = (1 - lm[landmark_idx].x) * w_img
            y = lm[landmark_idx].y * h_img
            return np.array([x, y])


        thumb = get_flipped_point(4)
        index = get_flipped_point(8)
        pinch_center = 0.5 * (thumb + index)

        raw_hand_point = (cx + pinch_center[0] * s, cy + pinch_center[1] * s)

        # Aplicar suavizado a la posición de la mano
        if smoothed_hand_pos is None:
            smoothed_hand_pos = raw_hand_point
        else:
            smoothed_x = exponential_smoothing(raw_hand_point[0], smoothed_hand_pos[0], SMOOTHING_FACTOR)
            smoothed_y = exponential_smoothing(raw_hand_point[1], smoothed_hand_pos[1], SMOOTHING_FACTOR)
            smoothed_hand_pos = (smoothed_x, smoothed_y)

        hand_point = smoothed_hand_pos
        pinch_val = pinch_metric(lm, w_img, h_img)

        if pinch_val is not None:
            # Histéresis mejorada para detección de pinch
            if pinch_state == "open" and pinch_val < PINCH_CLOSE:
                pinch_state = "closed"
            elif pinch_state == "closed" and pinch_val > PINCH_OPEN:
                pinch_state = "open"
    else:
        # Reset suavizado si no se detecta mano
        smoothed_hand_pos = None

    # Control del péndulo
    bob = bob_from_angle(PIVOT, theta, L_PIX)
    if hand_point is not None:
        dist_to_bob = vec_len((hand_point[0] - bob[0], hand_point[1] - bob[1]))
        near_bob = dist_to_bob < 80

        if pinch_state == "closed" and (dragging or near_bob):
            dragging = True
            flipped_hand_x = WIN_W - hand_point[0]

            u = np.array([flipped_hand_x - PIVOT[0], hand_point[1] - PIVOT[1]], dtype=np.float32)
            norm = np.linalg.norm(u)
            if norm > 1e-6:
                # Limitar la longitud máxima para evitar comportamientos extraños
                u = (u / norm) * min(norm, L_PIX * 1.1)  # Permitir pequeño estiramiento
                bob = (PIVOT[0] + u[0], PIVOT[1] + u[1])
                theta = angle_from_points(PIVOT, bob)
                omega = 0.0
        else:
            if dragging and pinch_state == "open":
                if len(pos_hist) >= 4:
                    v_tan_list = []
                    for i in range(1, len(pos_hist)):
                        p0, p1 = np.array(pos_hist[i - 1]), np.array(pos_hist[i])
                        dt_i = max(1e-4, time_hist[i] - time_hist[i - 1])
                        v_i = (p1 - p0) / dt_i
                        r = np.array([bob[0] - PIVOT[0], bob[1] - PIVOT[1]])
                        r_norm = np.linalg.norm(r) + 1e-6
                        t_hat = np.array([-r[1], r[0]]) / r_norm
                        v_tan_list.append(float(np.dot(v_i, t_hat)))

                    if v_tan_list:  # Verificar que la lista no esté vacía
                        v_tan = float(np.median(v_tan_list))
                        omega = clamp(v_tan / L_PIX, -10.0, 10.0)
                dragging = False

    # Guardar historial
    bob = bob_from_angle(PIVOT, theta, L_PIX)
    pos_hist.append(bob)
    time_hist.append(time.perf_counter())

    # Física (con protección contra ángulos extremos)
    while acc >= DT and not dragging:
        # Limitar ángulos extremos para mayor estabilidad
        theta = clamp(theta, -math.pi * 0.9, math.pi * 0.9)

        alpha = -(g_eff / L_PIX) * math.sin(theta) - DAMP * omega
        omega += DT * alpha
        theta += DT * omega
        acc -= DT

    # ---------- Render ----------
    screen.fill((15, 17, 26))

    # Feed de cámara
    frame_vis = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_vis = cv2.flip(frame_vis, 1)
    surf = pygame.image.frombuffer(frame_vis.tobytes(), (w_img, h_img), "RGB")
    surf = pygame.transform.smoothscale(surf, (int(w_img * s), int(h_img * s)))
    screen.blit(surf, (cx, cy))

    # Péndulo
    bob = bob_from_angle(PIVOT, theta, L_PIX)
    pygame.draw.circle(screen, (220, 220, 220), to_pygame_coords(*PIVOT), 6)
    pygame.draw.line(screen, (200, 200, 200), to_pygame_coords(*PIVOT), to_pygame_coords(*bob), 4)

    # Color de la bola según estado
    ball_color = (120, 180, 255) if dragging else (255, 160, 120)
    pygame.draw.circle(screen, ball_color, to_pygame_coords(*bob), 18)

    # Indicador de mano
    if hand_point is not None:
        hand_color = (80, 220, 120) if pinch_state == "closed" else (220, 80, 120)
        pygame.draw.circle(screen, hand_color, to_pygame_coords(*hand_point), 10)

        # Línea visual cuando está cerca del péndulo
        if vec_len((hand_point[0] - bob[0], hand_point[1] - bob[1])) < 100:
            pygame.draw.line(screen, (255, 255, 0), to_pygame_coords(*hand_point),
                             to_pygame_coords(*bob), 2)

    # HUD mejorado
    hud_lines = [
        f"Pinch: {pinch_state} | Arrastrando: {dragging}",
        f"Distancia pinch: {pinch_val:.2f}" if pinch_val is not None else "Mano no detectada",
        f"Ángulo: {math.degrees(theta):.1f}° | Velocidad: {omega:.2f} rad/s",
        f"Gravedad efectiva: {g_eff:.1f} px/s²"
    ]

    for i, line in enumerate(hud_lines):
        txt = font.render(line, True, (235, 235, 235))
        screen.blit(txt, (16, WIN_H - 90 + i * 22))

    pygame.display.flip()
    clock.tick(60)

# ---------- Cleanup ----------
cap.release()
hands.close()
pygame.quit()