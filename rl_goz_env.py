import math
import os
import random
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from model_utils import CLOSED_LABEL, OPEN_LABEL, iter_labeled_images, load_eye_model, predict_open_probability, project_root


class DriverDrowsinessEnv(gym.Env):
    """A more RL-appropriate driver monitoring simulator with latent fatigue dynamics."""

    metadata = {"render_modes": ["human"]}

    ACTION_IDLE = 0
    ACTION_WARN = 1
    ACTION_STRONG_ALERT = 2

    def __init__(
        self,
        model_path=None,
        data_dir=None,
        episode_length=90,
        history_length=8,
        closed_threshold=0.5,
        seed=None,
    ):
        super().__init__()
        root_dir = project_root()
        self.data_dir = data_dir or os.path.join(root_dir, "veriseti")
        self.model_path = model_path
        self.episode_length = episode_length
        self.history_length = history_length
        self.closed_threshold = closed_threshold
        self.random = random.Random(seed)
        self.last_action = self.ACTION_IDLE

        self.model = load_eye_model(model_path)
        self.dataset = iter_labeled_images(self.data_dir)
        self.samples_by_label = {
            OPEN_LABEL: [item for item in self.dataset if item["label"] == OPEN_LABEL],
            CLOSED_LABEL: [item for item in self.dataset if item["label"] == CLOSED_LABEL],
        }
        self._prediction_cache = {}

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.zeros(8, dtype=np.float32),
            high=np.ones(8, dtype=np.float32),
            dtype=np.float32,
        )

        self.history = deque(maxlen=self.history_length)
        self.step_idx = 0
        self.fatigue_level = 0.0
        self.alert_cooldown = 0.0
        self.current_sample = None
        self.last_info = {}

    def _open_probability(self, sample):
        image_path = sample["path"]
        if image_path not in self._prediction_cache:
            self._prediction_cache[image_path] = predict_open_probability(self.model, image_path)
        return self._prediction_cache[image_path]

    def _sample_image_for_current_state(self):
        drowsy_bias = 1.0 / (1.0 + math.exp(-8.0 * (self.fatigue_level - 0.58)))
        closed_recent = sum(item["predicted_closed"] for item in self.history) / float(
            max(1, len(self.history))
        )
        action_pressure = sum((item["action"] == self.ACTION_STRONG_ALERT) for item in self.history) / float(
            max(1, len(self.history))
        )

        closed_probability = np.clip(
            0.15 + 0.7 * drowsy_bias + 0.2 * closed_recent - 0.25 * self.alert_cooldown - 0.1 * action_pressure,
            0.02,
            0.98,
        )
        label = CLOSED_LABEL if self.random.random() < closed_probability else OPEN_LABEL
        return self.random.choice(self.samples_by_label[label])

    def _predicted_closed_streak(self):
        streak = 0
        for item in reversed(self.history):
            if item["predicted_closed"]:
                streak += 1
            else:
                break
        return streak

    def _simulated_yawn_count(self):
        yawn_probability = np.clip(0.05 + 0.45 * self.fatigue_level - 0.2 * self.alert_cooldown, 0.0, 0.75)
        if self.random.random() < yawn_probability:
            return 1
        return 0

    def _build_observation(self):
        closed_probs = [1.0 - item["open_prob"] for item in self.history]
        latest_closed_prob = closed_probs[-1] if closed_probs else 0.0
        mean_closed = float(np.mean(closed_probs)) if closed_probs else 0.0
        max_closed = float(np.max(closed_probs)) if closed_probs else 0.0
        predicted_closed_streak = self._predicted_closed_streak()
        closed_duration = min(predicted_closed_streak / float(self.history_length), 1.0)
        recent_actions = [item["action"] for item in self.history if item["action"] is not None]
        strong_ratio = (
            sum(action == self.ACTION_STRONG_ALERT for action in recent_actions) / float(len(recent_actions))
            if recent_actions
            else 0.0
        )
        recent_yawns = sum(item.get("yawn_count", 0) for item in self.history)
        yawn_count = min(recent_yawns / 3.0, 1.0)
        previous_alarm = self.last_action / float(self.ACTION_STRONG_ALERT)
        cooldown_remaining = float(np.clip(self.alert_cooldown, 0.0, 1.0))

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

    def _risk_score(self):
        if not self.history:
            return 0.0
        latest = self.history[-1]
        closed_probability = 1.0 - latest["open_prob"]
        predicted_closed_streak = self._predicted_closed_streak() / float(self.history_length)
        yawn_pressure = min(sum(item.get("yawn_count", 0) for item in self.history) / 3.0, 1.0)
        risk = (
            0.40 * self.fatigue_level
            + 0.30 * closed_probability
            + 0.20 * predicted_closed_streak
            + 0.10 * yawn_pressure
        )
        return float(np.clip(risk, 0.0, 1.0))

    def _transition_dynamics(self, action):
        baseline_drift = 0.03 + self.random.uniform(-0.01, 0.015)
        if action == self.ACTION_IDLE:
            action_effect = 0.0
        elif action == self.ACTION_WARN:
            action_effect = 0.08
        else:
            action_effect = 0.18

        self.fatigue_level = np.clip(
            self.fatigue_level + baseline_drift - action_effect - 0.05 * self.alert_cooldown,
            0.0,
            1.0,
        )

        if action == self.ACTION_STRONG_ALERT:
            self.alert_cooldown = 1.0
        elif action == self.ACTION_WARN:
            self.alert_cooldown = max(self.alert_cooldown, 0.45)
        else:
            self.alert_cooldown *= 0.82

    def _reward_for_action(self, action):
        risk = self._risk_score()
        latest_closed_prob = 1.0 - self.history[-1]["open_prob"]
        predicted_closed_streak = self._predicted_closed_streak()

        if risk >= 0.78:
            reward_table = {
                self.ACTION_IDLE: -3.8,
                self.ACTION_WARN: 0.8,
                self.ACTION_STRONG_ALERT: 3.2,
            }
        elif risk >= 0.55:
            reward_table = {
                self.ACTION_IDLE: -1.6,
                self.ACTION_WARN: 2.0,
                self.ACTION_STRONG_ALERT: 1.4,
            }
        elif risk >= 0.32:
            reward_table = {
                self.ACTION_IDLE: 0.7,
                self.ACTION_WARN: 0.2,
                self.ACTION_STRONG_ALERT: -0.9,
            }
        else:
            reward_table = {
                self.ACTION_IDLE: 1.0,
                self.ACTION_WARN: -0.5,
                self.ACTION_STRONG_ALERT: -1.5,
            }

        reward = reward_table[action]

        if predicted_closed_streak >= 4 and action == self.ACTION_STRONG_ALERT:
            reward += 1.0
        if predicted_closed_streak >= 4 and action == self.ACTION_IDLE:
            reward -= 1.0

        if latest_closed_prob > 0.8 and action == self.ACTION_WARN:
            reward += 0.3

        recent_actions = [item["action"] for item in self.history if item["action"] is not None]
        if recent_actions:
            strong_ratio = sum(a == self.ACTION_STRONG_ALERT for a in recent_actions) / float(len(recent_actions))
            if action == self.ACTION_STRONG_ALERT and strong_ratio > 0.45:
                reward -= 0.8
        if action == self.ACTION_STRONG_ALERT and self.alert_cooldown > 0.35:
            reward -= 1.0

        reward -= 0.15 * self.fatigue_level
        return reward

    def _push_current_state(self, action=None):
        open_prob = self._open_probability(self.current_sample)
        self.history.append(
            {
                "label": self.current_sample["label"],
                "open_prob": open_prob,
                "predicted_closed": open_prob < self.closed_threshold,
                "yawn_count": self._simulated_yawn_count(),
                "action": action,
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.random.seed(seed)

        self.history.clear()
        self.step_idx = 0
        self.fatigue_level = self.random.uniform(0.12, 0.42)
        self.alert_cooldown = 0.0
        self.last_action = self.ACTION_IDLE

        self.current_sample = self._sample_image_for_current_state()
        self._push_current_state(action=None)

        observation = self._build_observation()
        info = {
            "file_name": self.current_sample["file_name"],
            "label": self.current_sample["label"],
            "open_probability": self.history[-1]["open_prob"],
            "risk_score": self._risk_score(),
            "fatigue_level": self.fatigue_level,
        }
        self.last_info = info
        return observation, info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Gecersiz aksiyon: {action}")

        self.history[-1]["action"] = int(action)
        reward = self._reward_for_action(int(action))
        self._transition_dynamics(int(action))
        self.last_action = int(action)
        self.step_idx += 1

        terminated = self.step_idx >= self.episode_length
        truncated = False

        if not terminated:
            self.current_sample = self._sample_image_for_current_state()
            self._push_current_state(action=None)
            observation = self._build_observation()
        else:
            observation = np.zeros(self.observation_space.shape, dtype=np.float32)

        info = {
            "file_name": self.current_sample["file_name"],
            "label": self.current_sample["label"],
            "open_probability": self.history[-1]["open_prob"],
            "risk_score": self._risk_score(),
            "fatigue_level": self.fatigue_level,
            "episode_complete": terminated,
        }
        self.last_info = info
        return observation, reward, terminated, truncated, info

    def render(self):
        if not self.last_info:
            print("Ortam henuz baslatilmadi.")
            return
        print(
            f"Adim={self.step_idx} risk={self.last_info.get('risk_score', 0.0):.2f} "
            f"fatigue={self.last_info.get('fatigue_level', 0.0):.2f} "
            f"acik_olasiligi={self.last_info.get('open_probability', 0.0):.2f}"
        )
