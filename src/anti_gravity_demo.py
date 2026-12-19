"""3D Sci-Fi Spatial File Explorer (Stark HUD Aesthetic) — Full Mouse/Keyboard + Gesture Controls"""

# ruff: noqa: F403, F405
import argparse
import logging
import math
import os
import random
import sys
import threading
import time
from typing import ClassVar

import cv2
import mediapipe as mp
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
from pygame.locals import *

# Initialize logging
logger = logging.getLogger("anti_gravity")
logging.basicConfig(level=logging.INFO)

# Sci-Fi Cyan color palette
CYAN_GLOW = (0.0, 0.8, 1.0)
CYAN_DIM = (0.0, 0.4, 0.5)
CYAN_BRIGHT = (0.0, 1.0, 1.0)
RED_GLOW = (1.0, 0.2, 0.2)
GREEN_GLOW = (0.2, 1.0, 0.4)
WHITE = (1.0, 1.0, 1.0)


def create_text_texture(
    text: str, font: pygame.font.Font, color: tuple
) -> tuple[int, int, int]:
    """Render Pygame text to an OpenGL texture."""
    r, g, b = int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)
    text_surface = font.render(text, True, (r, g, b), (0, 0, 0))
    text_surface.set_colorkey((0, 0, 0))

    text_data = pygame.image.tostring(text_surface, "RGBA", True)
    width, height = text_surface.get_size()

    texture = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        text_data,
    )

    return texture, width, height


def draw_ring(radius: float, segments: int = 32):
    """Draw a 2D wireframe ring."""
    glBegin(GL_LINE_LOOP)
    for i in range(segments):
        theta = 2.0 * math.pi * float(i) / float(segments)
        glVertex3f(radius * math.cos(theta), radius * math.sin(theta), 0.0)
    glEnd()


class ContextMenu:
    """A simple context menu rendered on screen for file operations."""

    ITEMS: ClassVar[list[str]] = ["Open / Play", "Delete", "File Info", "Cancel"]
    COLORS: ClassVar[list[tuple[float, ...]]] = [
        GREEN_GLOW,
        RED_GLOW,
        CYAN_GLOW,
        CYAN_DIM,
    ]

    def __init__(self):
        self.visible = False
        self.screen_x = 0
        self.screen_y = 0
        self.selected_index = -1
        self.target_node = None

    def show(self, screen_x: int, screen_y: int, node):
        self.visible = True
        self.screen_x = screen_x
        self.screen_y = screen_y
        self.target_node = node
        self.selected_index = -1

    def hide(self):
        self.visible = False
        self.target_node = None
        self.selected_index = -1

    def hit_test(self, mx: int, my: int, display_h: int) -> int:
        """Return the index of the menu item under (mx, my), or -1."""
        if not self.visible:
            return -1
        item_w, item_h = 200, 35
        for i, _ in enumerate(self.ITEMS):
            ix = self.screen_x
            iy = self.screen_y + i * item_h
            if ix <= mx <= ix + item_w and iy <= my <= iy + item_h:
                return i
        return -1

    def draw_2d(self, screen: pygame.Surface, font: pygame.font.Font):
        """Draw the context menu on a Pygame overlay surface."""
        if not self.visible:
            return
        item_w, item_h = 200, 35
        for i, label in enumerate(self.ITEMS):
            x = self.screen_x
            y = self.screen_y + i * item_h
            # Background
            bg_color = (30, 50, 60) if i != self.selected_index else (0, 100, 120)
            pygame.draw.rect(screen, bg_color, (x, y, item_w, item_h))
            # Border
            border_color = (0, 200, 255) if i == self.selected_index else (0, 100, 130)
            pygame.draw.rect(screen, border_color, (x, y, item_w, item_h), 1)
            # Text
            r, g, b = self.COLORS[i]
            text_surf = font.render(
                label, True, (int(r * 255), int(g * 255), int(b * 255))
            )
            screen.blit(text_surf, (x + 10, y + 6))


class DataNode:
    """Represents a file as a sci-fi holographic data node."""

    def __init__(
        self,
        filepath: str = "",
        filename: str = "",
        font: pygame.font.Font | None = None,
    ):
        self.x = random.uniform(-5, 5)
        self.y = random.uniform(-3, 3)
        self.z = random.uniform(-12, -6)

        # Slower, smoother drift
        self.vx = random.uniform(-0.005, 0.005)
        self.vy = random.uniform(-0.005, 0.005)
        self.vz = random.uniform(-0.005, 0.005)

        # Ring rotation speeds
        self.rot_speed_1 = random.uniform(-1.0, 1.0)
        self.rot_speed_2 = random.uniform(-2.0, 2.0)
        self.rot_speed_3 = random.uniform(-0.5, 0.5)

        self.ring_angle_1 = 0.0
        self.ring_angle_2 = 0.0
        self.ring_angle_3 = 0.0

        # Base tilt
        self.rx = random.uniform(0, 360)
        self.ry = random.uniform(0, 360)

        self.grabbed = False
        self.hovered = False
        self.deleting = False  # animation flag

        # File info
        self.filepath = filepath
        self.filename = filename
        self.is_dir = (
            os.path.isdir(filepath) if filepath and filepath != "None" else False
        )
        self.texture = None
        self.tex_w = 0
        self.tex_h = 0

        if font and filename:
            color = CYAN_BRIGHT if self.is_dir else CYAN_GLOW
            self.texture, self.tex_w, self.tex_h = create_text_texture(
                filename, font, color
            )

    def update(self):
        if self.deleting:
            # Shrink and fade out
            self.ring_angle_1 += 10
            self.ring_angle_2 += 15
            self.ring_angle_3 += 20
            return

        if not self.grabbed:
            self.x += self.vx
            self.y += self.vy
            self.z += self.vz

            if self.x > 6 or self.x < -6:
                self.vx *= -1
            if self.y > 4 or self.y < -4:
                self.vy *= -1
            if self.z > -4 or self.z < -15:
                self.vz *= -1

        self.ring_angle_1 += self.rot_speed_1
        self.ring_angle_2 += self.rot_speed_2
        self.ring_angle_3 += self.rot_speed_3

    def draw(self):
        glPushMatrix()
        glTranslatef(self.x, self.y, self.z)
        glRotatef(self.rx, 1, 0, 0)
        glRotatef(self.ry, 0, 1, 0)

        scale = 1.3 if self.hovered else 1.0
        glScalef(scale, scale, scale)

        # Color selection
        if self.deleting:
            glColor4f(RED_GLOW[0], RED_GLOW[1], RED_GLOW[2], 0.8)
        elif self.grabbed:
            glColor4f(1.0, 1.0, 1.0, 1.0)
        elif self.hovered:
            glColor4f(CYAN_GLOW[0], CYAN_GLOW[1], CYAN_GLOW[2], 1.0)
        else:
            glColor4f(CYAN_DIM[0], CYAN_DIM[1], CYAN_DIM[2], 0.8)

        # Ring 1 (outer)
        glPushMatrix()
        glRotatef(self.ring_angle_1, 0, 0, 1)
        draw_ring(0.8, 32)
        glPopMatrix()

        # Ring 2 (rotated X)
        glPushMatrix()
        glRotatef(90, 1, 0, 0)
        glRotatef(self.ring_angle_2, 0, 0, 1)
        draw_ring(0.6, 24)
        glPopMatrix()

        # Ring 3 (rotated Y)
        glPushMatrix()
        glRotatef(90, 0, 1, 0)
        glRotatef(self.ring_angle_3, 0, 0, 1)
        draw_ring(0.4, 16)
        glPopMatrix()

        # Central core dot
        glPointSize(4.0)
        glBegin(GL_POINTS)
        glVertex3f(0, 0, 0)
        glEnd()
        glPopMatrix()

        # HUD text + connecting line
        if self.texture is not None:
            text_y_offset = 1.5 if self.hovered else 1.2

            # Connecting line
            glColor4f(CYAN_DIM[0], CYAN_DIM[1], CYAN_DIM[2], 0.5)
            glBegin(GL_LINES)
            glVertex3f(self.x, self.y, self.z)
            glVertex3f(self.x, self.y + text_y_offset, self.z)
            glEnd()

            # Text billboard
            glPushMatrix()
            glTranslatef(self.x, self.y + text_y_offset, self.z)

            tex_scale = 0.008
            w = self.tex_w * tex_scale
            h = self.tex_h * tex_scale

            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, self.texture)

            if self.hovered or self.grabbed:
                glColor4f(1, 1, 1, 1.0)
            else:
                glColor4f(CYAN_GLOW[0], CYAN_GLOW[1], CYAN_GLOW[2], 0.8)

            glBegin(GL_QUADS)
            glTexCoord2f(0, 0)
            glVertex3f(-w / 2, -h / 2, 0)
            glTexCoord2f(1, 0)
            glVertex3f(w / 2, -h / 2, 0)
            glTexCoord2f(1, 1)
            glVertex3f(w / 2, h / 2, 0)
            glTexCoord2f(0, 1)
            glVertex3f(-w / 2, h / 2, 0)
            glEnd()

            glDisable(GL_TEXTURE_2D)
            glPopMatrix()


class GestureInput:
    """Lightweight in-process hand tracker that feeds cursor/click/scroll into the 3D scene."""

    PINCH_THRESHOLD = 0.045
    SCROLL_SENSITIVITY = 15
    SMOOTHING = 0.35

    def __init__(self):
        self.active = False
        self.cursor_x = 0.0  # normalised 0-1
        self.cursor_y = 0.0
        self.clicking = False
        self.right_clicking = False
        self.scroll_delta = 0.0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._prev_pinch = False
        self._prev_scroll_y: float | None = None
        self._smooth_x = 0.5
        self._smooth_y = 0.5

    def start(self):
        if self.active:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="gesture-input"
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.active = False

    @staticmethod
    def _open_camera():
        backends = (
            [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        )
        for backend in backends:
            for idx in range(5):
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        logger.info(
                            "Gesture input: opened webcam index=%d backend=%s",
                            idx,
                            backend,
                        )
                        return cap
                    cap.release()
        return None

    @staticmethod
    def _count_fingers(lm):
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        count = 0
        if abs(lm[4].x - lm[2].x) > abs(lm[3].x - lm[2].x):
            count += 1
        for t, p in zip(tips, pips):
            if lm[t].y < lm[p].y:
                count += 1
        return count

    @staticmethod
    def _dist(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2) ** 0.5

    def _loop(self):
        cap = self._open_camera()
        if cap is None:
            logger.error("Gesture input: could not open webcam")
            return
        self.active = True
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path="src/hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        detector = vision.HandLandmarker.create_from_options(options)

        try:
            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                detection_result = detector.detect(mp_image)

                if detection_result.hand_landmarks:
                    lm = detection_result.hand_landmarks[0]
                    fingers = self._count_fingers(lm)
                    pinch = self._dist(lm[4], lm[8]) < self.PINCH_THRESHOLD

                    # Cursor from index finger (mirror-flipped already)
                    raw_x = lm[8].x
                    raw_y = lm[8].y
                    self._smooth_x += (raw_x - self._smooth_x) * self.SMOOTHING
                    self._smooth_y += (raw_y - self._smooth_y) * self.SMOOTHING
                    self.cursor_x = max(0.0, min(1.0, self._smooth_x))
                    self.cursor_y = max(0.0, min(1.0, self._smooth_y))

                    # Open palm = idle
                    if fingers == 5:
                        self.clicking = False
                        self.right_clicking = False
                        self._prev_pinch = False
                        self._prev_scroll_y = None
                        self.scroll_delta = 0.0
                    # Fist = right click
                    elif fingers == 0:
                        if not self._prev_pinch:
                            self.right_clicking = True
                            self._prev_pinch = True
                        else:
                            self.right_clicking = False
                    # Two fingers = scroll
                    elif fingers == 2 and not pinch:
                        avg_y = (lm[8].y + lm[12].y) / 2
                        if self._prev_scroll_y is not None:
                            delta = (
                                self._prev_scroll_y - avg_y
                            ) * self.SCROLL_SENSITIVITY
                            self.scroll_delta = delta
                        self._prev_scroll_y = avg_y
                        self.clicking = False
                        self._prev_pinch = False
                    else:
                        self._prev_scroll_y = None
                        self.scroll_delta = 0.0
                        # Pinch = click/drag
                        self.clicking = pinch
                        self._prev_pinch = pinch
                        self.right_clicking = False
                else:
                    self.clicking = False
                    self.right_clicking = False
                    self._prev_pinch = False
                    self._prev_scroll_y = None
                    self.scroll_delta = 0.0

                time.sleep(0.001)
        finally:
            cap.release()
            detector.close()
            self.active = False


def draw_hud_overlay(
    screen: pygame.Surface,
    font: pygame.font.Font,
    display: tuple,
    target_dir: str,
    node_count: int,
    gesture_active: bool = False,
):
    """Draw HUD info panel on the 2D Pygame overlay."""
    screen.fill((0, 0, 0, 0))  # Transparent

    # Top-left: Directory info
    title = font.render(f"DIR: {os.path.basename(target_dir)}", True, (0, 200, 255))
    screen.blit(title, (15, 10))
    count_text = font.render(f"FILES: {node_count}", True, (0, 150, 200))
    screen.blit(count_text, (15, 35))

    # Gesture status indicator
    if gesture_active:
        gesture_text = font.render("\u270b GESTURE CONTROL ACTIVE", True, (0, 255, 100))
        screen.blit(gesture_text, (15, 58))

    # Bottom: Controls
    controls = [
        "PINCH+DRAG: Move Node  |  DRAG UP: Close App  |  DRAG DOWN: Minimize",
        "DRAG LEFT: Delete  |  SHORT CLICK: Open  |  SCROLL/2-FINGERS: Zoom",
    ]
    y = display[1] - 55
    for line in controls:
        ctrl_text = font.render(line, True, (0, 120, 160))
        screen.blit(ctrl_text, (15, y))
        y += 22


def main():
    parser = argparse.ArgumentParser(description="3D Sci-Fi File Explorer")
    parser.add_argument("--dir", type=str, default=".", help="Directory to explore")
    args = parser.parse_args()

    target_dir = os.path.abspath(args.dir)
    logger.info(f"Starting 3D Sci-Fi Explorer for directory: {target_dir}")

    pygame.init()
    pygame.font.init()
    display = [1280, 720]
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption(f"Beru: Sci-Fi Spatial Explorer - {target_dir}")

    # Fonts
    font_name = (
        pygame.font.match_font("consolas")
        or pygame.font.match_font("courier")
        or pygame.font.get_default_font()
    )
    font_3d = pygame.font.Font(font_name, 28)
    font_hud = pygame.font.Font(font_name, 16)

    # 2D overlay surface (for HUD + context menu)
    overlay = pygame.Surface(display, pygame.SRCALPHA)

    # OpenGL setup
    glViewport(0, 0, display[0], display[1])
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, display[0] / display[1], 0.1, 50.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    # Camera zoom
    camera_z = -10.0
    camera_zoom_speed = 1.5  # pixels of scroll -> Z movement
    camera_z_min = -30.0
    camera_z_max = -2.0

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glEnable(GL_LINE_SMOOTH)
    glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
    glLineWidth(2.0)

    # Load files
    nodes: list[DataNode] = []
    try:
        files = sorted(os.listdir(target_dir))
        for f in files[:30]:
            filepath = os.path.join(target_dir, f)
            nodes.append(DataNode(filepath, f, font_3d))
    except Exception as e:
        logger.error(f"Failed to read directory {target_dir}: {e}")

    if not nodes:
        nodes = [DataNode("None", "Empty Directory", font_3d)]

    # Gesture input (in-process hand tracker)
    gesture = GestureInput()
    gesture.start()

    grabbed_node: DataNode | None = None
    grab_time = 0.0
    grab_start_pos = (0, 0)
    context_menu = ContextMenu()
    gesture_was_clicking = False
    gesture_was_right_clicking = False

    clock = pygame.time.Clock()
    running = True

    while running:
        # --- Gesture-driven synthetic events ---
        if gesture.active:
            # Map gesture cursor to window pixel coords
            g_mx = int(gesture.cursor_x * display[0])
            g_my = int(gesture.cursor_y * display[1])

            # Scroll from gesture (zoom)
            if abs(gesture.scroll_delta) > 0.005:
                scroll_amount = gesture.scroll_delta * 150
                camera_z += scroll_amount * 0.1 * camera_zoom_speed
                camera_z = max(camera_z_min, min(camera_z_max, camera_z))

            if not hasattr(gesture, "last_mx"):
                gesture.last_mx, gesture.last_my = g_mx, g_my

            rel_x = g_mx - gesture.last_mx
            rel_y = g_my - gesture.last_my
            gesture.last_mx, gesture.last_my = g_mx, g_my

            # Inject a MOUSEMOTION so the rest of the loop sees the gesture cursor
            pygame.event.post(
                pygame.event.Event(
                    pygame.MOUSEMOTION,
                    pos=(g_mx, g_my),
                    rel=(rel_x, rel_y),
                    buttons=(0, 0, 0),
                )
            )

            # Pinch start -> left click down
            if gesture.clicking and not gesture_was_clicking:
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONDOWN,
                        pos=(g_mx, g_my),
                        button=1,
                    )
                )
            # Pinch release -> left click up
            if not gesture.clicking and gesture_was_clicking:
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONUP,
                        pos=(g_mx, g_my),
                        button=1,
                    )
                )
            gesture_was_clicking = gesture.clicking

            # Fist -> right click
            if gesture.right_clicking and not gesture_was_right_clicking:
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONDOWN,
                        pos=(g_mx, g_my),
                        button=3,
                    )
                )
            if not gesture.right_clicking and gesture_was_right_clicking:
                pygame.event.post(
                    pygame.event.Event(
                        pygame.MOUSEBUTTONUP,
                        pos=(g_mx, g_my),
                        button=3,
                    )
                )
            gesture_was_right_clicking = gesture.right_clicking
        # --- Hover detection ---
        if gesture.active:
            mouse_x, mouse_y = (
                int(gesture.cursor_x * display[0]),
                int(gesture.cursor_y * display[1]),
            )
        else:
            mouse_x, mouse_y = pygame.mouse.get_pos()
        ndc_x = (mouse_x / display[0]) * 2 - 1
        ndc_y = -((mouse_y / display[1]) * 2 - 1)

        best_dist = 999.0
        hovered_node: DataNode | None = None

        for n in nodes:
            if n.deleting:
                continue
            n.hovered = False
            depth = abs(n.z - camera_z)
            if depth < 0.01:
                depth = 0.01
            proj_x = n.x / (depth * 0.1)
            proj_y = n.y / (depth * 0.1)
            dist = math.hypot(ndc_x - proj_x, ndc_y - proj_y)
            if dist < best_dist and dist < 0.8:
                best_dist = dist
                hovered_node = n

        if hovered_node and not grabbed_node and not context_menu.visible:
            hovered_node.hovered = True

        # --- Event handling ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if context_menu.visible:
                        context_menu.hide()
                    else:
                        running = False

            elif event.type == pygame.VIDEORESIZE:
                display[0], display[1] = event.w, event.h
                pygame.display.set_mode(display, DOUBLEBUF | OPENGL | RESIZABLE)
                overlay = pygame.Surface(display, pygame.SRCALPHA)
                glViewport(0, 0, display[0], display[1])
                glMatrixMode(GL_PROJECTION)
                glLoadIdentity()
                gluPerspective(45, display[0] / display[1], 0.1, 50.0)
                glMatrixMode(GL_MODELVIEW)

            elif event.type == pygame.MOUSEWHEEL:
                # Scroll to zoom camera (more responsive)
                camera_z += event.y * camera_zoom_speed
                camera_z = max(camera_z_min, min(camera_z_max, camera_z))

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    if context_menu.visible:
                        idx = context_menu.hit_test(mouse_x, mouse_y, display[1])
                        if idx >= 0:
                            node = context_menu.target_node
                            if idx == 0 and node:  # Open / Play
                                _open_file(node.filepath)
                            elif idx == 1 and node:  # Delete
                                _delete_file(node, nodes)
                            elif idx == 2 and node:  # File Info
                                _show_file_info(node)
                            # idx == 3 → Cancel (do nothing)
                        context_menu.hide()
                    elif hovered_node:
                        grabbed_node = hovered_node
                        grabbed_node.grabbed = True
                        grabbed_node.vx = 0
                        grabbed_node.vy = 0
                        grab_time = time.time()
                        grab_start_pos = (mouse_x, mouse_y)

                elif event.button == 3:  # Right click
                    if context_menu.visible:
                        context_menu.hide()
                    elif hovered_node:
                        context_menu.show(mouse_x, mouse_y, hovered_node)

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1 and grabbed_node:
                    duration = time.time() - grab_time
                    dx = mouse_x - grab_start_pos[0]
                    dy = mouse_y - grab_start_pos[1]

                    if dy < -150:
                        # Drag Up -> Close app
                        logger.info("Gesture: Drag Up -> Closing App")
                        running = False
                    elif dy > 150:
                        # Drag Down -> Minimize app
                        logger.info("Gesture: Drag Down -> Minimizing App")
                        pygame.display.iconify()
                    elif dx < -150:
                        # Drag Left -> Delete file
                        logger.info("Gesture: Drag Left -> Deleting File")
                        _delete_file(grabbed_node, nodes)
                    elif duration < 0.5 and abs(dx) < 20 and abs(dy) < 20:
                        # Short click -> Open file
                        if grabbed_node.filepath:
                            _open_file(grabbed_node.filepath)

                    grabbed_node.grabbed = False
                    grabbed_node = None

            elif event.type == pygame.MOUSEMOTION:
                if grabbed_node:
                    dx, dy = event.rel
                    sx = dx * 0.02
                    sy = -dy * 0.02
                    grabbed_node.x += sx
                    grabbed_node.y += sy
                    grabbed_node.vx = sx * 0.1
                    grabbed_node.vy = sy * 0.1
                    grabbed_node.rot_speed_1 = dy * 0.2
                    grabbed_node.rot_speed_2 = dx * 0.2

                if context_menu.visible:
                    context_menu.selected_index = context_menu.hit_test(
                        mouse_x, mouse_y, display[1]
                    )

        # --- Render 3D ---
        glClearColor(0.02, 0.02, 0.05, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glLoadIdentity()
        glTranslatef(0.0, 0.0, camera_z)

        # Remove deleted nodes
        nodes = [n for n in nodes if not n.deleting]

        for n in nodes:
            n.update()
            n.draw()

        # --- Render 2D overlay ---
        # Switch to 2D ortho projection for the HUD
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, display[0], display[1], 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # Draw HUD and context menu to the overlay surface, then blit to OpenGL
        draw_hud_overlay(
            overlay, font_hud, display, target_dir, len(nodes), gesture.active
        )
        context_menu.draw_2d(overlay, font_hud)

        # Convert the overlay to an OpenGL texture and render it as a fullscreen quad
        if hasattr(pygame.image, "tobytes"):
            overlay_data = pygame.image.tobytes(overlay, "RGBA", True)
        else:
            overlay_data = pygame.image.tostring(overlay, "RGBA", True)

        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGBA,
            display[0],
            display[1],
            0,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            overlay_data,
        )
        glEnable(GL_TEXTURE_2D)
        glColor4f(1, 1, 1, 1)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 1)
        glVertex2f(0, 0)
        glTexCoord2f(1, 1)
        glVertex2f(display[0], 0)
        glTexCoord2f(1, 0)
        glVertex2f(display[0], display[1])
        glTexCoord2f(0, 0)
        glVertex2f(0, display[1])
        glEnd()
        glDisable(GL_TEXTURE_2D)
        glDeleteTextures([tex_id])

        # Restore 3D projection
        glEnable(GL_DEPTH_TEST)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()

        pygame.display.flip()
        clock.tick(60)

    gesture.stop()
    pygame.quit()


def _open_file(filepath: str):
    """Open a file with the system default handler."""
    if not filepath or filepath == "None":
        return
    logger.info(f"Opening: {filepath}")
    try:
        if hasattr(os, "startfile"):
            os.startfile(filepath)
        else:
            import subprocess

            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.call([opener, filepath])
    except Exception as e:
        logger.error(f"Failed to open {filepath}: {e}")


def _delete_file(node: DataNode, nodes: list[DataNode]):
    """Delete a file and animate its removal."""
    if not node.filepath or node.filepath == "None":
        return
    logger.info(f"Deleting: {node.filepath}")
    try:
        if os.path.isdir(node.filepath):
            import shutil

            shutil.rmtree(node.filepath)
        else:
            os.remove(node.filepath)
        node.deleting = True  # triggers removal on next frame
    except Exception as e:
        logger.error(f"Failed to delete {node.filepath}: {e}")


def _show_file_info(node: DataNode):
    """Show file info in a Pygame message box (logged to console)."""
    if not node.filepath or node.filepath == "None":
        return
    try:
        stat = os.stat(node.filepath)
        size_mb = stat.st_size / (1024 * 1024)
        info = (
            f"File: {node.filename}\n"
            f"Path: {node.filepath}\n"
            f"Size: {size_mb:.2f} MB\n"
            f"Is Directory: {node.is_dir}"
        )
        logger.info(f"File Info:\n{info}")
        # Show a system popup
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, info, "Beru: File Info", 0x40)
        except Exception:
            pass
    except Exception as e:
        logger.error(f"Failed to get info for {node.filepath}: {e}")


if __name__ == "__main__":
    main()
