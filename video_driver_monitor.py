import argparse
import os
import time
from collections import deque
from tkinter import Label, Tk, TclError, filedialog

import cv2
import numpy as np
from PIL import Image, ImageTk
from stable_baselines3 import DQN

from live_driver_monitor import detect_eye_region
from model_utils import CLASS_NAMES, IMG_SIZE, load_eye_model, prepare_image_from_bgr, project_root

try:
    import winsound
except ImportError:  # pragma: no cover
    winsound = None


class VideoDriverMonitor:
    ACTION_IDLE = 0
    ACTION_WARN = 1
    ACTION_STRONG_ALERT = 2

    def __init__(
        self,
        video_path,
        history_length=8,
        closed_threshold=0.65,
        open_threshold=0.75,
        smoothing_alpha=0.35,
        process_every_n_frames=3,
        min_closed_seconds_for_alarm=1.5,
        alarm_cooldown_seconds=5.0,
        forced_alarm_seconds=2.0,
        max_tracking_misses=20,
        playback_delay_ms=1,
    ):
        self.root_dir = project_root()
        self.video_path = video_path
        self.cnn_model = load_eye_model()

        rl_path = os.path.join(self.root_dir, "drowsiness_dqn_alarm_v2.zip")
        if not os.path.exists(rl_path):
            raise FileNotFoundError("RL modeli bulunamadi. Once `python rl_train.py` calistirin.")
        self.rl_model = DQN.load(rl_path)

        self.history_length = history_length
        self.closed_threshold = closed_threshold
        self.open_threshold = open_threshold
        self.smoothing_alpha = smoothing_alpha
        self.process_every_n_frames = process_every_n_frames
        self.min_closed_seconds_for_alarm = min_closed_seconds_for_alarm
        self.alarm_cooldown_seconds = alarm_cooldown_seconds
        self.forced_alarm_seconds = forced_alarm_seconds
        self.max_tracking_misses = max_tracking_misses
        self.playback_delay_ms = playback_delay_ms

        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Video acilamadi: {self.video_path}")

        self.history = deque(maxlen=self.history_length)
        self.frame_index = 0
        self.last_open_probability = 0.5
        self.last_raw_open_probability = 0.5
        self.smoothed_open_probability = None
        self.currently_closed = False
        self.last_action = self.ACTION_IDLE
        self.last_status = "Bekleniyor"
        self.closed_since = None
        self.last_alarm_at = -1e9
        self.last_yawn_count = 0
        self.last_eye_box = None
        self.detection_miss_count = 0
        self.current_time = 0.0

        self.stop_requested = False
        self.use_tk_display = False
        self.tk_root = None
        self.tk_label = None

    def _video_time_seconds(self):
        position_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        if position_ms and position_ms > 0:
            return position_ms / 1000.0

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            return self.frame_index / fps
        return time.time()

    def _closed_duration(self):
        if self.closed_since is None:
            return 0.0
        return max(0.0, self.current_time - self.closed_since)

    def _closed_duration_ratio(self):
        return float(np.clip(self._closed_duration() / max(self.min_closed_seconds_for_alarm, 0.1), 0.0, 1.0))

    def _alarm_cooldown_remaining(self):
        elapsed = self.current_time - self.last_alarm_at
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

    def _build_observation(self):
        closed_probs = [1.0 - item["open_prob"] for item in self.history]
        latest_closed_prob = closed_probs[-1] if closed_probs else 0.0
        mean_closed = float(np.mean(closed_probs)) if closed_probs else 0.0
        max_closed = float(np.max(closed_probs)) if closed_probs else 0.0

        recent_actions = [item["action"] for item in self.history if item["action"] is not None]
        strong_ratio = (
            sum(action == self.ACTION_STRONG_ALERT for action in recent_actions) / float(len(recent_actions))
            if recent_actions
            else 0.0
        )
        recent_yawns = sum(item.get("yawn_count", 0) for item in self.history)
        yawn_count = min(recent_yawns / 3.0, 1.0)
        previous_alarm = self.last_action / float(self.ACTION_STRONG_ALERT)

        observation = np.array(
            [
                latest_closed_prob,
                self._closed_duration_ratio(),
                yawn_count,
                previous_alarm,
                self._alarm_cooldown_ratio(),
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

    def _maybe_alarm(self):
        if self.last_action != self.ACTION_STRONG_ALERT:
            return
        if self.closed_since is None:
            return
        if self._closed_duration() < self.min_closed_seconds_for_alarm:
            return
        if not self._can_alarm():
            return

        self.last_alarm_at = self.current_time
        if winsound is not None:
            winsound.Beep(1600, 300)

    def _request_stop(self, event=None):
        self.stop_requested = True

    def _init_tk_display(self):
        if self.tk_root is not None:
            return
        self.tk_root = Tk()
        self.tk_root.title("Video Surucu Uyku Takibi")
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
            cv2.imshow("Video Surucu Uyku Takibi", frame_bgr)
            return cv2.waitKey(self.playback_delay_ms) & 0xFF == ord("q")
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

    def _draw_overlay(self, frame, eye_box):
        if eye_box is not None:
            x_min, y_min, x_max, y_max = eye_box
            if self.last_action == self.ACTION_STRONG_ALERT:
                color = (0, 0, 255)
            elif self.last_action == self.ACTION_WARN:
                color = (0, 165, 255)
            elif self.detection_miss_count > 0:
                color = (255, 255, 0)
            else:
                color = (0, 255, 0)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)

        class_name = CLASS_NAMES[1] if self.last_open_probability >= 0.5 else CLASS_NAMES[0]
        cooldown = self._alarm_cooldown_remaining()
        lines = [
            f"CNN: {class_name} ({self.last_open_probability * 100:.1f}%) raw:{self.last_raw_open_probability * 100:.1f}%",
            f"RL Karari: {self.last_status}",
            f"Kapali sure: {self._closed_duration():.1f}s | Cooldown: {cooldown:.1f}s",
            "Q: cikis",
        ]

        for idx, line in enumerate(lines):
            color = (255, 255, 255)
            if idx == 1:
                color = (
                    (0, 0, 255)
                    if self.last_action == self.ACTION_STRONG_ALERT
                    else (0, 165, 255)
                    if self.last_action == self.ACTION_WARN
                    else (0, 255, 0)
                )
            cv2.putText(frame, line, (20, 30 + idx * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    def run(self):
        print("Video takip basladi. Cikmak icin pencere aktifken 'q' tusuna basin.")
        while True:
            ok, frame = self.cap.read()
            if not ok:
                print("Video tamamlandi.")
                break

            self.frame_index += 1
            self.current_time = self._video_time_seconds()
            display_frame = frame.copy()
            eye_box, using_tracked_box = self._resolve_eye_box(frame)

            if eye_box is not None and self.frame_index % self.process_every_n_frames == 0:
                x_min, y_min, x_max, y_max = eye_box
                eye_crop = frame[y_min:y_max, x_min:x_max]
                raw_open_probability = self._predict_open_probability(eye_crop)
                open_probability = self._smooth_open_probability(raw_open_probability)
                predicted_closed = self._update_closed_state(open_probability)

                if predicted_closed:
                    if self.closed_since is None:
                        self.closed_since = self.current_time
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

                closed_duration = self._closed_duration()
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
                self.last_raw_open_probability = raw_open_probability
                self.last_open_probability = open_probability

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
            elif eye_box is None:
                self.last_status = "Goz bulunamadi"

            self._maybe_alarm()
            self._draw_overlay(display_frame, eye_box)

            if self._show_frame(display_frame):
                break

        self.cap.release()
        self._close_display()


def choose_video_file():
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Video Sec",
        filetypes=[
            ("Video Dosyalari", "*.mp4;*.avi;*.mov;*.mkv;*.wmv"),
            ("Tum Dosyalar", "*.*"),
        ],
    )
    root.destroy()
    return file_path


def parse_args():
    parser = argparse.ArgumentParser(description="Video uzerinden surucu uyku/alarm testi.")
    parser.add_argument("video", nargs="?", help="Test edilecek video dosyasi")
    parser.add_argument("--closed-threshold", type=float, default=0.65)
    parser.add_argument("--open-threshold", type=float, default=0.75)
    parser.add_argument("--smoothing-alpha", type=float, default=0.35)
    parser.add_argument("--min-closed-seconds", type=float, default=1.5)
    parser.add_argument("--cooldown-seconds", type=float, default=5.0)
    parser.add_argument("--forced-alarm-seconds", type=float, default=2.0)
    parser.add_argument("--max-tracking-misses", type=int, default=20)
    parser.add_argument("--process-every", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = args.video or choose_video_file()
    if not video_path:
        print("Video secilmedi.")
        return

    VideoDriverMonitor(
        video_path=video_path,
        closed_threshold=args.closed_threshold,
        open_threshold=args.open_threshold,
        smoothing_alpha=args.smoothing_alpha,
        min_closed_seconds_for_alarm=args.min_closed_seconds,
        alarm_cooldown_seconds=args.cooldown_seconds,
        forced_alarm_seconds=args.forced_alarm_seconds,
        max_tracking_misses=args.max_tracking_misses,
        process_every_n_frames=max(1, args.process_every),
    ).run()


if __name__ == "__main__":
    main()
