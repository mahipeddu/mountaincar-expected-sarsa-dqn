# Deep Expected SARSA on MountainCar-v0

This repository implements a Deep Q-Network (DQN) with an **Expected SARSA** update rule to solve the classic `MountainCar-v0` control task from OpenAI Gymnasium.

The project supports both **online RL training** and optional **offline pretraining** from a dataset of transitions.

## Project structure

- `training.py` – trains a DQN with Expected SARSA on `MountainCar-v0`, optionally using offline data.
- `testing.py` – loads a trained model and runs a single test episode with human rendering.
- `Offline.pt` – example trained model that used offline data (loaded in `testing.py` when `use_offline_model = True`).
- `Without_offline.pt` – example trained model trained only online.
- `models/`, `models_1/`, `models_2/` – saved checkpoints from different training runs (e.g. `DQN_offline_true_epXXXX.pt`).
- `rewards_offline_*.png` – saved reward curves from previous experiments.

## Requirements

This project uses Python and PyTorch. A minimal environment should include:

- Python 3.9+ (recommended)
- [gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- [pygame](https://www.pygame.org/)
- [numpy](https://numpy.org/)
- [pandas](https://pandas.pydata.org/)
- [matplotlib](https://matplotlib.org/)
- [torch](https://pytorch.org/)

You can install these with pip:

```bash
pip install gymnasium[box2d] pygame numpy pandas matplotlib torch
```

> Note: choose the appropriate PyTorch install command for your CUDA/CPU setup from the official website if the above fails.

## Training

The main training loop is in `training.py`. By default it trains on `MountainCar-v0` **without** offline data.

Key features:
- DQN that takes **state and action** as input and predicts a scalar Q-value.
- Expected SARSA target using a softmax policy over normalized Q-values.
- Replay buffer with optional seeding from offline data.
- Target network and epsilon-greedy exploration.

### Configure offline data (optional)

The script contains a helper `load_offline_data(path, min_score)` that expects a CSV with the following columns (grouped by `Play #`):

1. `Play #` – trajectory identifier
2. `state` – state vector encoded as a string like `[x, x_dot]`
3. `action` – discrete action index
4. `reward` – scalar reward
5. `next_state` – next-state vector in the same format as `state`
6. `terminated` – 0/1 terminal flag

To enable offline data:

1. Uncomment and configure the block at the bottom of `training.py`:

   ```python
   path = 'car_dataset.csv'
   min_score = -np.inf  # or a threshold to filter trajectories
   offline_data = load_offline_data(path, min_score)
   use_offline_data = True
   ```

2. Ensure `car_dataset.csv` exists in the repo root (or update `path`).

During training, the script will:
- Pre-fill the replay buffer with offline transitions.
- Optionally restrict early episodes to training only from offline data (`offline_only_episodes`).

### Run training

From the repo root (`/home/peddu/sem6/rl/prog4`):

```bash
python training.py
```

This will:
- Train for 2000 episodes (see `num_episodes` in `training.py`).
- Save the final model as `DQN_offline_true` or `DQN_offline_false` depending on `use_offline_data`.
- Plot and save a reward curve as `reward_plot.png`.

You can modify hyperparameters such as learning rate, discount factor, replay buffer size, and exploration rate directly in `training.py`.

## Evaluation / Testing

To visually test a trained agent, use `testing.py`.

At the top of the file you’ll see:

```python
use_offline_model = True
model_path_with_offline = "Offline.pt"
model_path_without_offline = "Without_offline.pt"
model_path = model_path_with_offline if use_offline_model else model_path_without_offline
```

Either:
- Set `use_offline_model = True` and place your offline-trained weights in `Offline.pt`, or
- Set `use_offline_model = False` and place your purely online-trained weights in `Without_offline.pt`.

Then run:

```bash
python testing.py
```

This will:
- Create `MountainCar-v0` with `render_mode='human'`.
- Load the chosen model.
- Run one episode, printing state, action, and reward at each step and the total episode reward at the end.

Close the render window to finish the run.

## Notes

- Both training and testing assume a CUDA-capable GPU and default to `device = torch.device("cuda")`. If you are on CPU only, change these lines to `torch.device("cpu")` in both `training.py` and `testing.py`.
- Checkpoint files under `models*/` are not loaded automatically; they are archives from previous experiments.

## License

This repository is for educational use. Add a LICENSE file if you intend to distribute or reuse this code commercially.
