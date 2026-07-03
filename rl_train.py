import os

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from model_utils import project_root
from rl_goz_env import DriverDrowsinessEnv


def main():
    root_dir = project_root()
    env = Monitor(
        DriverDrowsinessEnv(
            model_path=None,
            data_dir=os.path.join(root_dir, "veriseti"),
            episode_length=90,
            history_length=8,
            closed_threshold=0.5,
        )
    )

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=15000,
        learning_starts=1000,
        batch_size=64,
        gamma=0.98,
        train_freq=4,
        target_update_interval=750,
        exploration_fraction=0.3,
        exploration_final_eps=0.04,
        verbose=1,
        tensorboard_log=os.path.join(root_dir, "tensorboard_rl"),
    )

    print("RL egitimi basliyor...")
    model.learn(total_timesteps=20000)
    save_path = os.path.join(root_dir, "drowsiness_dqn_alarm_v2")
    model.save(save_path)
    env.close()
    print(f"Egitim tamamlandi. Model kaydedildi: {save_path}.zip")


if __name__ == "__main__":
    main()
