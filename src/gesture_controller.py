"""Hand gesture controller - uses MediaPipe + OpenCV to track hands and pyautogui to control mouse."""

import contextlib
import logging
import threading
import time

import cv2
import mediapipe as mp
import pyautogui

logger = logging.getLogger("agent")

# Disable pyautogui fail-safe (moving mouse to corner won't crash)
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


class GestureController:
    """Tracks hand landmarks via webcam and maps gestures to mouse/keyboard actions."""

    # Distance thresholds (normalised to hand size)
    PINCH_THRESHOLD = 0.045
    SCROLL_SENSITIVITY = 15
    SMOOTHING_FACTOR = 0.35  # lower = smoother but more latent

    def __init__(self) -> None:
        self._running = False
        self._thread: threading.Thread | None = None
        self._sensitivity: float = 1.0
        self._show_overlay: bool = True

        # Screen dimensions
        self._screen_w, self._screen_h = pyautogui.size()

        # Smoothed cursor position
        self._smooth_x: float = self._screen_w / 2
        self._smooth_y: float = self._screen_h / 2

        # State tracking
        self._prev_pinch: bool = False
        self._dragging: bool = False
        self._prev_scroll_y: float | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def sensitivity(self) -> float:
        return self._sensitivity

    @sensitivity.setter
    def sensitivity(self, value: float) -> None:
        self._sensitivity = max(0.1, min(3.0, value))

    def start(self, show_overlay: bool = True) -> None:
        """Start gesture tracking in a background thread."""
        if self._running:
            return
        self._show_overlay = show_overlay
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="gesture-ctrl"
        )
        self._thread.start()
        logger.info("Gesture controller started (overlay=%s)", show_overlay)

    def stop(self) -> None:
        """Stop gesture tracking."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("Gesture controller stopped")

    @staticmethod
    def _count_fingers(lm) -> int:
        """Count the number of extended fingers."""
        tips = [8, 12, 16, 20]  # index, middle, ring, pinky tip IDs
        pips = [6, 10, 14, 18]  # corresponding PIP joint IDs

        count = 0
        # Thumb: compare tip.x vs IP joint.x (works for right hand)
        if abs(lm[4].x - lm[2].x) > abs(lm[3].x - lm[2].x):
            count += 1

        # Other fingers: tip.y < pip.y means extended (y is inverted in image coords)
        for tip_id, pip_id in zip(tips, pips):
            if lm[tip_id].y < lm[pip_id].y:
                count += 1

        return count

    @staticmethod
    def _distance(lm1, lm2) -> float:
        """Euclidean distance between two landmarks."""
        return (
            (lm1.x - lm2.x) ** 2 + (lm1.y - lm2.y) ** 2 + (lm1.z - lm2.z) ** 2
        ) ** 0.5

    def _run_loop(self) -> None:
        """Main gesture tracking loop — runs in a background thread."""
        cap = self._open_camera()
        if cap is None:
            logger.error("Cannot open webcam for gesture control — tried indices 0-4")
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        # NOTE: Assumes hand_landmarker.task is in the current dir or src/ directory
        model_path = (
            "src/hand_landmarker.task"
            if __import__("os").path.exists("src/hand_landmarker.task")
            else "hand_landmarker.task"
        )

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        detector = vision.HandLandmarker.create_from_options(options)

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Flip horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                frame_h, frame_w, _ = frame.shape

                # Convert to RGB for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                results = detector.detect(mp_image)

                if results.hand_landmarks:
                    hand_lm = results.hand_landmarks[0]

                    # Draw landmarks on overlay (basic approximation since solutions.drawing_utils is unavailable)
                    if self._show_overlay:
                        for lm in hand_lm:
                            x, y = int(lm.x * frame_w), int(lm.y * frame_h)
                            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                    self._process_gestures(hand_lm, frame_w, frame_h)
                else:
                    # No hand detected — reset states
                    self._prev_pinch = False
                    if self._dragging:
                        pyautogui.mouseUp()
                        self._dragging = False
                    self._prev_scroll_y = None

                if self._show_overlay:
                    # Draw status info
                    status = "GESTURE CONTROL ACTIVE"
                    cv2.putText(
                        frame,
                        status,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        "Press 'Q' to stop",
                        (10, frame_h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (200, 200, 200),
                        1,
                    )

                    cv2.imshow("Beru Gesture Control", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        self._running = False
                        break
                else:
                    time.sleep(0.001)  # Tiny sleep to prevent CPU spinning

        finally:
            cap.release()
            if self._show_overlay:
                cv2.destroyAllWindows()
            detector.close()

            # Clean up state
            if self._dragging:
                with contextlib.suppress(Exception):
                    pyautogui.mouseUp()
                self._dragging = False
            self._prev_pinch = False
            self._prev_scroll_y = None
            self._running = False

    def _process_gestures(self, lm, frame_w: int, frame_h: int) -> None:
        """Interpret hand landmarks and perform mouse actions."""

        index_tip = lm[8]  # Index finger tip
        thumb_tip = lm[4]  # Thumb tip
        middle_tip = lm[12]  # Middle finger tip

        fingers_up = self._count_fingers(lm)
        pinch_dist = self._distance(thumb_tip, index_tip)
        is_pinch = pinch_dist < self.PINCH_THRESHOLD

        # --- Gesture: Open palm (5 fingers) = no action / idle ---
        if fingers_up == 5:
            self._prev_pinch = False
            if self._dragging:
                pyautogui.mouseUp()
                self._dragging = False
            self._prev_scroll_y = None
            return

        # --- Gesture: Fist (0 fingers) = right click ---
        if fingers_up == 0:
            if not self._prev_pinch:  # Use prev_pinch as generic "already acted" flag
                pyautogui.rightClick()
                self._prev_pinch = True
            return

        # --- Gesture: Two fingers (index + middle) = scroll ---
        if fingers_up == 2 and not is_pinch:
            avg_y = (index_tip.y + middle_tip.y) / 2
            if self._prev_scroll_y is not None:
                delta = (
                    (self._prev_scroll_y - avg_y)
                    * self.SCROLL_SENSITIVITY
                    * self._sensitivity
                )
                if abs(delta) > 0.02:
                    scroll_amount = int(delta * 100)
                    pyautogui.scroll(scroll_amount)
            self._prev_scroll_y = avg_y
            self._prev_pinch = False
            return
        else:
            self._prev_scroll_y = None

        # --- Move cursor (index finger pointing) ---
        # Map index finger position to screen coordinates
        raw_x = index_tip.x * self._screen_w * self._sensitivity
        raw_y = index_tip.y * self._screen_h * self._sensitivity

        # Clamp to screen bounds
        raw_x = max(0, min(self._screen_w - 1, raw_x))
        raw_y = max(0, min(self._screen_h - 1, raw_y))

        # Apply exponential smoothing
        self._smooth_x += (raw_x - self._smooth_x) * self.SMOOTHING_FACTOR
        self._smooth_y += (raw_y - self._smooth_y) * self.SMOOTHING_FACTOR

        pyautogui.moveTo(int(self._smooth_x), int(self._smooth_y), _pause=False)

        # --- Gesture: Pinch = click or drag ---
        if is_pinch:
            if not self._prev_pinch:
                # Pinch just started
                pyautogui.mouseDown()
                self._dragging = True
            self._prev_pinch = True
        else:
            if self._prev_pinch and self._dragging:
                # Pinch released — complete the click or drag
                pyautogui.mouseUp()
                self._dragging = False
            self._prev_pinch = False

    @staticmethod
    def _open_camera() -> "cv2.VideoCapture | None":
        """Try multiple camera indices and backends to find a working webcam."""
        import sys

        backends = (
            [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        )
        for backend in backends:
            for idx in range(5):
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    # Verify we can actually read a frame
                    ret, _ = cap.read()
                    if ret:
                        logger.info("Opened webcam: index=%d, backend=%s", idx, backend)
                        return cap
                    cap.release()
        return None


# Module-level singleton
gesture_controller = GestureController()
