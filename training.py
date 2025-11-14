import numpy as np
import pandas as pd
import gymnasium as gym
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import copy


def load_offline_data(path, min_score):    
    state_data = []
    action_data = []
    reward_data = []
    next_state_data = []
    terminated_data = []
    
    dataset = pd.read_csv(path)
    dataset_group = dataset.groupby('Play #')
    for play_no, df in dataset_group:
        start_idx = 0
        if isinstance(df.iloc[0, 1], str) and '{}' in df.iloc[0, 1]:
            start_idx = 1
        
        df = df[start_idx:]
        state = []
        for s in df.iloc[:, 1]:
            if isinstance(s, str):
                s = s.replace('[', '').replace(']', '').split()
                state.append([float(val.strip(',')) for val in s])
            else:
                state.append(s)
        state = np.array(state)
        
        action = np.array(df.iloc[:, 2]).astype(int)
        reward = np.array(df.iloc[:, 3]).astype(np.float32)
        
        # Parse next_state with the same approach
        next_state = []
        for s in df.iloc[:, 4]:
            if isinstance(s, str):
                s = s.replace('[', '').replace(']', '').split()
                next_state.append([float(val.strip(',')) for val in s])
            else:
                next_state.append(s)
        next_state = np.array(next_state)
        
        terminated = np.array(df.iloc[:, 5]).astype(int)
        
        total_reward = np.sum(reward)
        if total_reward >= min_score:
            state_data.append(state)
            action_data.append(action)
            reward_data.append(reward)
            next_state_data.append(next_state)
            terminated_data.append(terminated)
    
    if not state_data:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
            
    state_data = np.concatenate(state_data)
    action_data = np.concatenate(action_data)
    reward_data = np.concatenate(reward_data)
    next_state_data = np.concatenate(next_state_data)
    terminated_data = np.concatenate(terminated_data)
    
    print(f"Loaded {len(state_data)} samples from offline data")
    return state_data, action_data, reward_data, next_state_data, terminated_data


def plot_reward(total_reward_per_episode, window_length):
    """
    Plot total reward per episode and moving average
    
    Args:
        total_reward_per_episode: List of rewards for each episode
        window_length: Window size for moving average
    """

    moving_avg = []
    for i in range(len(total_reward_per_episode)):
        if i < window_length:
            moving_avg.append(np.mean(total_reward_per_episode[:i+1]))
        else:
            moving_avg.append(np.mean(total_reward_per_episode[i-window_length+1:i+1]))
    

    plt.figure(figsize=(10, 6))
    plt.plot(total_reward_per_episode, label='Total Reward per Episode', alpha=0.6)
    plt.plot(moving_avg, label=f'Moving Average (window={window_length})', linewidth=2)
    

    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Training Progress - Deep Expected SARSA')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    

    plt.savefig('reward_plot.png')
    plt.show()


def DQN_training(env, offline_data, use_offline_data):
    """
    Train a DQN with Expected SARSA update rule
    
    Args:
        env: Gymnasium environment
        offline_data: Tuple of (states, actions, rewards, next_states, dones)
        use_offline_data: Whether to use offline data for training
        
    Returns:
        model: Trained DQN model
        total_reward_per_episode: Array of rewards for each episode
    """
    class DQN(nn.Module):
        """DQN Architecture 1: Takes state and action as input, outputs Q-value"""
        def __init__(self, state_dim, action_dim, hidden_size=64):
            super().__init__()
            self.state_dim = state_dim
            self.action_dim = action_dim
            
            # Input is state and one-hot encoded action
            self.network = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, 1)
            )
            
            # Initialize weights
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.constant_(m.bias, 0)
        
        def forward(self, state, action):
            """Forward pass through the network"""
            # Convert action to one-hot encoding
            if isinstance(action, int) or (isinstance(action, np.ndarray) and action.size == 1):
                # If action is a single integer, convert to tensor
                action_int = action if isinstance(action, int) else action.item()
                action_one_hot = torch.zeros(1, self.action_dim)
                action_one_hot[0, action_int] = 1
            else:
                # If action is a batch of integers
                batch_size = state.shape[0]
                action_one_hot = torch.zeros(batch_size, self.action_dim)
                for i in range(batch_size):
                    action_one_hot[i, int(action[i])] = 1
            

            x = torch.cat([state, action_one_hot], dim=1)
            return self.network(x)
        
        def get_q_values(self, state):
            """Calculate Q-values for all actions given state(s)"""

            if len(state.shape) == 1:
                state = state.unsqueeze(0)
            
            batch_size = state.shape[0]
            q_values = torch.zeros(batch_size, self.action_dim)
            
            # Calculate Q-value for each action
            for action in range(self.action_dim):
                action_tensor = torch.tensor([action] * batch_size)
                q_values[:, action] = self.forward(state, action_tensor).squeeze()
            
            return q_values

    # ReplayBuffer class definition
    class ReplayBuffer:
        """Simple replay buffer to store transitions"""
        def __init__(self, capacity):
            self.buffer = deque(maxlen=capacity)
        
        def add(self, state, action, reward, next_state, done):
            """Add transition to buffer"""
            self.buffer.append((state, action, reward, next_state, done))
        
        def sample(self, batch_size):
            """Sample a batch of transitions"""
            batch = random.sample(self.buffer, min(len(self.buffer), batch_size))
            states, actions, rewards, next_states, dones = zip(*batch)
            return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)
        
        def __len__(self):
            return len(self.buffer)


    def normalize_q_values(q_values, nu=1e-5):
        """Normalize Q-values for softmax calculation"""
        # Convert to numpy for calculation
        q_np = q_values.detach().numpy()
        

        if len(q_np.shape) > 1:
            q_np = q_np.flatten()
        

        max_abs_q = np.max(np.abs(q_np))
        normalized_q = q_np / (max_abs_q + nu)
        
        return normalized_q

    def exploree(q_values, temperature=1.0, nu=1e-5):
        """Calculate action probabilities using softmax of normalized Q-values"""
        norm_q = normalize_q_values(q_values, nu)
        
        if len(norm_q.shape) > 1:
            norm_q = norm_q.flatten()
        
        max_q = np.max(norm_q)
        exp_q = np.exp((norm_q - max_q) / temperature)
        probs = exp_q / np.sum(exp_q)
        
        return probs

    def epsilon_greedy_policy(q_values, epsilon, temperature=1.0):
        """Epsilon-greedy policy with softmax exploration"""
        if np.random.random() < epsilon:
            probs = exploree(q_values, temperature)
            action = np.random.choice(len(probs), p=probs)
        else:

            action = torch.argmax(q_values).item()
        
        return action

    def calculate_expected_sarsa_target(q_values, epsilon, temperature=1.0):
        """
        Calculate expected target using Expected SARSA
        This is a weighted average of Q-values based on policy probabilities
        """
        # Get action probabilities from softmax
        probs = exploree(q_values, temperature)
        
        # Ensure q_values is flattened if needed
        q_np = q_values.detach().numpy()
        if len(q_np.shape) > 1:
            q_np = q_np.flatten()
        
        # Calculate expected value
        expected_value = torch.tensor(np.sum(probs * q_np))
        
        return expected_value

    # Hyperparameters
    learning_rate = 0.001
    gamma = 0.99  # Discount factor
    buffer_size = 50000
    batch_size = 64
    target_update = 10 
    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.995
    temperature = 1.0  # left as 1 
    nu = 1e-5  
    min_replay_size = 1000  
    offline_only_episodes = 200  
    
   
    device = torch.device("cuda")
    

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # Initialize networks
    predict_net = DQN(state_dim, action_dim).to(device)
    target_net = copy.deepcopy(predict_net).to(device)
    target_net.eval()  # Target net is only used for inference
    
    optimizer = optim.Adam(predict_net.parameters(), lr=learning_rate)
    replay_buffer = ReplayBuffer(buffer_size)
    
    if use_offline_data and len(offline_data[0]) > 0:
        states, actions, rewards, next_states, dones = offline_data
        for i in range(len(states)):
            replay_buffer.add(states[i], actions[i], rewards[i], next_states[i], dones[i])
        print(f"Added {len(states)} transitions from offline data to replay buffer")
    
    total_reward_per_episode = []
    epsilon = epsilon_start
    best_reward = -float('inf')

    num_episodes = 2000
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            state_tensor = torch.FloatTensor(state).to(device)
            q_values = predict_net.get_q_values(state_tensor)
            action = epsilon_greedy_policy(q_values, epsilon, temperature)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            
            # Store transition in replay buffer
            # Only add online data if we're past the offline-only period
            if not use_offline_data or episode >= offline_only_episodes:
                replay_buffer.add(state, action, reward, next_state, done)
            
            state = next_state
            
            if len(replay_buffer) > min_replay_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
                
                states_tensor = torch.FloatTensor(states).to(device)
                actions_tensor = torch.LongTensor(actions).to(device)
                rewards_tensor = torch.FloatTensor(rewards).to(device)
                next_states_tensor = torch.FloatTensor(next_states).to(device)
                dones_tensor = torch.FloatTensor(dones).to(device)
                
                # Get current Q-values
                batch_size = states.shape[0]
                current_q = torch.zeros(batch_size)
                
                for i in range(batch_size):
                    current_q[i] = predict_net(
                        states_tensor[i].unsqueeze(0), 
                        actions_tensor[i].item()
                    ).squeeze()
                
                # Get next Q-values using target network
                with torch.no_grad():
                    next_q_values = target_net.get_q_values(next_states_tensor)
                    
                    # Calculate expected value for each next state
                    expected_values = torch.zeros(batch_size)
                    for i in range(batch_size):
                        if dones_tensor[i] == 1:
                            expected_values[i] = 0.0
                        else:
                            expected_values[i] = calculate_expected_sarsa_target(
                                next_q_values[i], 
                                epsilon, 
                                temperature
                            )
                    
                    # Calculate target
                    target_q = rewards_tensor + gamma * expected_values * (1 - dones_tensor)
                
            
                loss = nn.MSELoss()(current_q, target_q)
                
                # Optimize model
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        # Update target network
        if episode % target_update == 0:
            target_net.load_state_dict(predict_net.state_dict())
        
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        
        total_reward_per_episode.append(episode_reward)
        avg_reward = np.mean(total_reward_per_episode[-100:]) if episode >= 100 else np.mean(total_reward_per_episode)

        if (episode + 1) % 10 == 0:
            print(f"Episode {episode+1}/{num_episodes} | Reward: {episode_reward:.2f} | Avg Reward: {avg_reward:.2f} | Epsilon: {epsilon:.3f}")
        
        # Save best model
        if avg_reward > best_reward:
            best_reward = avg_reward
    
    return predict_net, np.array(total_reward_per_episode)


env = gym.make('MountainCar-v0')

path = 'car_dataset.csv' 
min_score = -np.inf 
offline_data = load_offline_data(path, min_score)

use_offline_data = False


final_model, total_reward_per_episode = DQN_training(env, offline_data, use_offline_data)

if use_offline_data:
    model_name = "DQN_offline_true"
else:
    model_name = "DQN_offline_false"

torch.save(final_model.state_dict(), model_name)

window_length = 50   
plot_reward(total_reward_per_episode, window_length)

env.close()