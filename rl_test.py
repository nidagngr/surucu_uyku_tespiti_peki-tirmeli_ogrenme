import os

from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from model_utils import project_root
from rl_goz_env import DriverDrowsinessEnv


def main():
    root_dir = project_root()
    model_path = os.path.join(root_dir, "drowsiness_dqn_alarm_v2.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError("Kayitli RL modeli bulunamadi. Once `python rl_train.py` calistirin.")

    env = Monitor(
        DriverDrowsinessEnv(
            model_path=None,
            data_dir=os.path.join(root_dir, "veriseti"),
            episode_length=90,
            history_length=8,
            closed_threshold=0.5,
        )
    )
    model = DQN.load(model_path, env=env)
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10, deterministic=True)
    print(f"Ortalama odul: {mean_reward:.2f}")
    print(f"Odul std sapmasi: {std_reward:.2f}")
    env.close()


if __name__ == "__main__":
    main()
