import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.vec_env import SubprocVecEnv
import config
from env.manhattan_env import ManhattanEnv

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("logs",   exist_ok=True)

# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------

def train_scenario(scenario: str, total_timesteps: int = 200_000):
    print(f"\n{'='*50}")
    print(f"Training scenario: {scenario.upper()}")
    print(f"{'='*50}")

    # vectorized env for training (4 parallel envs = faster)
    train_env = make_vec_env(
        lambda: ManhattanEnv(scenario=scenario),
        n_envs=64,
        vec_env_cls=SubprocVecEnv
    )

    # separate env for evaluation during training
    eval_env = ManhattanEnv(scenario=scenario)

    # stop early if agent hits a good reward threshold
    stop_callback = StopTrainingOnRewardThreshold(
        reward_threshold=1000.0,
        verbose=1
    )

    config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
    
    # evaluate every 5000 steps, save best model
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"models/{scenario}/{config_tag}/",
        log_path=f"logs/{scenario}/",
        eval_freq=5_000,
        n_eval_episodes=20,
        callback_on_new_best=stop_callback,
        verbose=1
    )

    config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
    # PPO agent
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=1024,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01, # explore more
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=1,
        tensorboard_log=f"logs/tensorboard/{config_tag}/",
        device="cuda"
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        tb_log_name=scenario
    )

    # save final model as well
    config_tag = f"g{config.GRID_SIZE}_p{config.NUM_PASSENGERS}_par{config.NUM_PARCELS}"
    model.save(f"models/{scenario}/{config_tag}/final_model")
    print(f"\nSaved: models/{scenario}/{config_tag}/final_model")

    train_env.close()
    eval_env.close()

# ---------------------------------------------------------------------------
# Random policy baseline
# ---------------------------------------------------------------------------

def random_baseline(scenario: str, n_episodes: int = 100):
    env = ManhattanEnv(scenario=scenario)
    total_rewards = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        total_rewards.append(episode_reward)

    env.close()

    mean_reward = sum(total_rewards) / len(total_rewards)
    print(f"  Random baseline [{scenario}]: mean reward = {mean_reward:.2f}")
    return mean_reward

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scenarios = [
        #config.SCENARIO_PEOPLE,
        #config.SCENARIO_PARCELS,
        config.SCENARIO_MIXED,
    ]

    # random baselines first
    # print("\nComputing random baselines...")
    # baselines = {}
    # for scenario in scenarios:
    #     baselines[scenario] = random_baseline(scenario)

    # train all scenarios
    for scenario in scenarios:
        train_scenario(scenario, total_timesteps=60_000_000)

    print("\n" + "="*50)
    print("All training complete.")
    # print("\nRandom baselines:")
    # for scenario, reward in baselines.items():
    #     print(f"  {scenario}: {reward:.2f}")
    print("\nTo view TensorBoard:")
    print("  tensorboard --logdir logs/tensorboard")
    print("="*50)