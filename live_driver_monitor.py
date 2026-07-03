import argparse
import os
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageTk
from stable_baselines3 import DQN
from tkinter import Label, Tk, TclError

from model_utils import CLASS_NAMES, IMG_SIZE, load_eye_model, prepare_image_from_bgr, project_root

try:
    import winsound
except ImportError:  # pragma: no cover
    winsound = None


def detect_eye_region(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    height, width = gray.shape

    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    profile_face_cascade_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
    eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    profile_face_cascade = cv2.CascadeClassifier(profile_face_cascade_path)
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    faces = list(face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(60, 60)))
    faces += list(profile_face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(60, 60)))
    search_regions = []
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
        eye_y1 = y + int(0.18 * h)
        eye_y2 = y + int(0.62 * h)
        eye_x1 = x + int(0.05 * w)
        eye_x2 = x + int(0.95 * w)
        search_regions.append((eye_x1, eye_y1, eye_x2, eye_y2))
    else:
        search_regions.append((0, 0, width, height))

    candidates = []
    for x1, y1, x2, y2 in search_regions:
        roi_gray = gray[y1:y2, x1:x2]
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.08, minNeighbors=4, minSize=(18, 18))
        for ex, ey, ew, eh in eyes:
            candidates.append((x1 + ex, y1 + ey, ew, eh))

    if not candidates and len(faces) > 0:
        return search_regions[0]

    if not candidates:
        return None

    candidates = sorted(candidates, key=lambda item: item[2] * item[3], reverse=True)[:2]
    x_min = min(x for (x, _, _, _) in candidates)
    y_min = min(y for (_, y, _, _) in candidates)
    x_max = max(x + w for (x, _, w, _) in candidates)
    y_max = max(y + h for (_, y, _, h) in candidates)

    margin_x = int(0.35 * (x_max - x_min))
    margin_y = int(0.45 * (y_max - y_min))
    return (
        max(0, x_min - margin_x),
        max(0, y_min - margin_y),
        min(width, x_max + margin_x),
        min(height, y_max + margin_y),
    )


class LiveDriverMonitor:
    ACTION_IDLE = 0
    ACTION_WARN = 1
    ACTION_STRONG_ALERT = 2

    def __init__(
        self,
        camera_index=0,
        history_length=8,
        closed_threshold=0.65,
        open_threshold=0.75,
        smoothing_alpha=0.35,
        process_every_n_frames=3,
        min_closed_seconds_for_alarm=1.5,
        alarm_cooldown_seconds=5.0,
        forced_alarm_seconds=2.0,
        max_tracking_misses=20,
    ):
        self.root_dir = project_root()
        self.cnn_model = load_eye_model()
        rl_path = os.path.join(self.root_dir, "drowsiness_dqn_alarm_v2.zip")
        if not os.path.exists(rl_path):
            raise FileNotFoundError("RL modeli bulunamadi. Once `python rl_train.py` calistirin.")
        self.rl_model = DQN.load(rl_path)

        self.camera_index = camera_index
        self.history_length = history_length
        self.closed_threshold = closed_threshold
        self.open_threshold = open_threshold
        self.smoothing_alpha = smoothing_alpha
        self.process_every_n_frames = process_every_n_frames
        self.min_closed_seconds_for_alarm = min_closed_seconds_for_alarm
        self.alarm_cooldown_seconds = alarm_cooldown_seconds
        self.forced_alarm_seconds = forced_alarm_seconds
        self.max_tracking_misses = max_tracking_misses

        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("Kamera acilamadi. Farkli bir kamera indeksi deneyin.")

        self.history = deque(maxlen=self.history_length)
        self.frame_index = 0
        self.last_open_probability = 0.5
        self.last_raw_open_probability = 0.5
        self.smoothed_open_probability = None
        self.currently_closed = False
        self.last_action = 0
        self.last_status = "Bekleniyor"
        self.last_alarm_at = 0.0
        self.closed_since = None
        self.last_yawn_count = 0
        self.last_eye_box = None
        self.detection_miss_count = 0
        self.stop_requested = False
        self.use_tk_display = False
        self.tk_root = None
        self.tk_label = None

    def _build_observation(self):
        closed_probs = [1.0 - item["open_prob"] for item in self.history]
        latest_closed_prob = closed_probs[-1] if closed_probs else 0.0
        mean_closed = float(np.mean(closed_probs)) if closed_probs else 0.0
        max_closed = float(np.max(closed_probs)) if closed_probs else 0.0

        predicted_closed_streak = 0
        for item in reversed(self.history):
            if item["predicted_closed"]:
                predicted_closed_streak += 1
            else:
                break
        closed_duration = self._closed_duration_ratio()

        recent_actions = [item["action"] for item in self.history if item["action"] is not None]
        strong_ratio = (
            sum(action == self.ACTION_STRONG_ALERT for action in recent_actions) / float(len(recent_actions))
            if recent_actions
            else 0.0
        )
        recent_yawns = sum(item.get("yawn_count", 0) for item in self.history)
        yawn_count = min(recent_yawns / 3.0, 1.0)
        previous_alarm = self.last_action / float(self.ACTION_STRONG_ALERT)
        cooldown_remaining = self._alarm_cooldown_ratio()

        observation = np.array(
            [
                latest_closed_prob,
                closed_duration,
                yawn_count,
                previous_alarm,
                cooldown_remaining,
                mean_closed,
                max_closed,
                strong_ratio,
            ],
            dtype=np.float32,
        )
        return np.clip(observation, 0.0, 1.0)

    def _predict_open_probability(self, eye_crop):
        model_input = prepare_image_from_bgr(eye_crop, image_size=IMG_SIZE)
        return float(self.cnn_model.predict(model_input, verbose=0)[0][0])

    def _smooth_open_probability(self, open_probability):
        if self.smoothed_open_probability is None:
            self.smoothed_open_probability = open_probability
        else:
            alpha = float(np.clip(self.smoothing_alpha, 0.0, 1.0))
            self.smoothed_open_probability = (
                alpha * open_probability + (1.0 - alpha) * self.smoothed_open_probability
            )
        return self.smoothed_open_probability

    def _update_closed_state(self, open_probability):
        if self.currently_closed:
            if open_probability >= self.open_threshold:
                self.currently_closed = False
        elif open_probability <= self.closed_threshold:
            self.currently_closed = True
        return self.currently_closed

    def _closed_duration(self):
        if self.closed_since is None:
            return 0.0
        return time.time() - self.closed_since

    def _closed_duration_ratio(self):
        return float(np.clip(self._closed_duration() / max(self.min_closed_seconds_for_alarm, 0.1), 0.0, 1.0))

    def _alarm_cooldown_remaining(self):
        if self.last_alarm_at <= 0:
            return 0.0
        elapsed = time.time() - self.last_alarm_at
        return max(0.0, self.alarm_cooldown_seconds - elapsed)

    def _alarm_cooldown_ratio(self):
        if self.alarm_cooldown_seconds <= 0:
            return 0.0
        return float(np.clip(self._alarm_cooldown_remaining() / self.alarm_cooldown_seconds, 0.0, 1.0))

    def _can_alarm(self):
        return self._alarm_cooldown_remaining() <= 0.0

    def _resolve_eye_box(self, frame):
        eye_box = detect_eye_region(frame)
        if eye_box is not None:
            self.last_eye_box = eye_box
            self.detection_miss_count = 0
            return eye_box, False

        self.detection_miss_count += 1
        if self.last_eye_box is not None and self.detection_miss_count <= self.max_tracking_misses:
            return self.last_eye_box, True
        return None, False

    def _maybe_alarm(self):
        if self.last_action != self.ACTION_STRONG_ALERT:
            return
        if self.closed_since is None:
            return
        if time.time() - self.closed_since < self.min_closed_seconds_for_alarm:
            return
        if not self._can_alarm():
            return
        self.last_alarm_at = time.time()
        if winsound is not None:
            winsound.Beep(1600, 300)

    def _request_stop(self, event=None):
        self.stop_requested = True

    def _init_tk_display(self):
        if self.tk_root is not None:
            return
        self.tk_root = Tk()
        self.tk_root.title("Canli Surucu Uyku Takibi")
        self.tk_root.bind("q", self._request_stop)
        self.tk_root.protocol("WM_DELETE_WINDOW", self._request_stop)
        self.tk_label = Label(self.tk_root)
        self.tk_label.pack()

    def _show_with_tk(self, frame_bgr):
        self._init_tk_display()
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image_rgb)
        tk_image = ImageTk.PhotoImage(image=image)
        self.tk_label.imgtk = tk_image
        self.tk_label.configure(image=tk_image)
        try:
            self.tk_root.update_idletasks()
            self.tk_root.update()
        except TclError:
            self.stop_requested = True
        return self.stop_requested

    def _show_frame(self, frame_bgr):
        if self.use_tk_display:
            return self._show_with_tk(frame_bgr)

        try:
            cv2.imshow("Canli Surucu Uyku Takibi", frame_bgr)
            return cv2.waitKey(1) & 0xFF == ord("q")
        except cv2.error as exc:
            if "function is not implemented" not in str(exc):
                raise
            self.use_tk_display = True
            print("OpenCV pencere destegi yok, Tkinter goruntu penceresine geciliyor.")
            return self._show_with_tk(frame_bgr)

    def _close_display(self):
        if self.tk_root is not None:
            try:
                self.tk_root.destroy()
            except TclError:
                pass
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def run(self):
        print("Canli takip basladi. Cikmak icin pencere aktifken 'q' tusuna basin.")
        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("Kameradan goruntu alinamadi.")
                break

            self.frame_index += 1
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()
            eye_box, using_tracked_box = self._resolve_eye_box(frame)

            if eye_box is not None and self.frame_index % self.process_every_n_frames == 0:
                x_min, y_min, x_max, y_max = eye_box
                eye_crop = frame[y_min:y_max, x_min:x_max]
                raw_open_probability = self._predict_open_probability(eye_crop)
                open_probability = self._smooth_open_probability(raw_open_probability)
                predicted_closed = self._update_closed_state(open_probability)
                now = time.time()
                if predicted_closed:
                    if self.closed_since is None:
                        self.closed_since = now
                else:
                    self.closed_since = None
                self.history.append(
                    {
                        "open_prob": open_probability,
                        "predicted_closed": predicted_closed,
                        "yawn_count": self.last_yawn_count,
                        "action": None,
                    }
                )
                observation = self._build_observation()
                action, _ = self.rl_model.predict(observation, deterministic=True)

                self.last_raw_open_probability = raw_open_probability
                self.last_open_probability = open_probability
                if predicted_closed and self.closed_since is not None:
                    closed_duration = now - self.closed_since
                else:
                    closed_duration = 0.0

                # Optional safety override. Disabled by default unless a threshold is provided.
                if (
                    self.forced_alarm_seconds is not None
                    and closed_duration >= self.forced_alarm_seconds
                    and self._can_alarm()
                ):
                    action = self.ACTION_STRONG_ALERT
                elif action == self.ACTION_STRONG_ALERT and not self._can_alarm():
                    action = self.ACTION_WARN if predicted_closed else self.ACTION_IDLE

                self.last_action = int(action)
                self.history[-1]["action"] = self.last_action

                if self._alarm_cooldown_remaining() > 0 and predicted_closed:
                    self.last_status = f"Cooldown ({self._alarm_cooldown_remaining():.1f}s)"
                elif self.last_action == self.ACTION_STRONG_ALERT and closed_duration >= self.min_closed_seconds_for_alarm:
                    self.last_status = "Guclu Alarm"
                elif self.last_action == self.ACTION_WARN:
                    self.last_status = f"Uyari ({closed_duration:.1f}s)"
                elif predicted_closed:
                    self.last_status = f"Kapali ({closed_duration:.1f}s)"
                else:
                    self.last_status = "Normal"
                if using_tracked_box and self.last_status == "Normal":
                    self.last_status = "Takip"

            if eye_box is not None:
                x_min, y_min, x_max, y_max = eye_box
                if self.last_action == self.ACTION_STRONG_ALERT:
                    color = (0, 0, 255)
                elif self.last_action == self.ACTION_WARN:
                    color = (0, 165, 255)
                elif using_tracked_box:
                    color = (255, 255, 0)
                else:
                    color = (0, 255, 0)
                cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max), color, 2)
            else:
                self.last_status = "Goz bulunamadi"

            class_name = CLASS_NAMES[1] if self.last_open_probability >= 0.5 else CLASS_NAMES[0]
            line1 = (
                f"CNN: {class_name} ({self.last_open_probability * 100:.1f}%) "
                f"raw:{self.last_raw_open_probability * 100:.1f}%"
            )
            line2 = f"RL Karari: {self.last_status}"
            line3 = "Q: cikis"

            cv2.putText(display_frame, line1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(
                display_frame,
                line2,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255)
                if self.last_action == self.ACTION_STRONG_ALERT
                else (0, 165, 255)
                if self.last_action == self.ACTION_WARN
                else (0, 255, 0),
                2,
            )
            cv2.putText(display_frame, line3, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            if self.last_action == self.ACTION_STRONG_ALERT:
                self._maybe_alarm()

            if self._show_frame(display_frame):
                break

        self.cap.release()
        self._close_display()


def parse_args():
    parser = argparse.ArgumentParser(description="Canli kamera uzerinden surucu uyku/alarm takibi.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--closed-threshold", type=float, default=0.65)
    parser.add_argument("--open-threshold", type=float, default=0.75)
    parser.add_argument("--smoothing-alpha", type=float, default=0.35)
    parser.add_argument("--min-closed-seconds", type=float, default=1.5)
    parser.add_argument("--cooldown-seconds", type=float, default=5.0)
    parser.add_argument("--forced-alarm-seconds", type=float, default=2.0)
    parser.add_argument("--max-tracking-misses", type=int, default=20)
    parser.add_argument("--process-every", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    LiveDriverMonitor(
        camera_index=args.camera_index,
        closed_threshold=args.closed_threshold,
        open_threshold=args.open_threshold,
        smoothing_alpha=args.smoothing_alpha,
        min_closed_seconds_for_alarm=args.min_closed_seconds,
        alarm_cooldown_seconds=args.cooldown_seconds,
        forced_alarm_seconds=args.forced_alarm_seconds,
        max_tracking_misses=args.max_tracking_misses,
        process_every_n_frames=max(1, args.process_every),
    ).run()
