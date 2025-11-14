import numpy as np
import gymnasium as gym
import pygame
import torch
from torch import nn

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_sizes=[128, 128]):
        super(DQN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        layers = []
        input_dim = state_dim + action_dim
        
        for h_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, h_size))
            layers.append(nn.ReLU())
            input_dim = h_size
        
        layers.append(nn.Linear(input_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, state, action):
        if isinstance(action, int):
            action = torch.tensor([action], device=state.device)
        
        if action.dim() > 1:
            action = action.squeeze()
        
        if action.dim() == 0:
            action = action.unsqueeze(0)
        
        batch_size = state.size(0)
        action_one_hot = torch.zeros(batch_size, self.action_dim, device=state.device)
        
        if action.size(0) != batch_size:
            if action.size(0) == 1 and batch_size > 1:
                action = action.repeat(batch_size)
        
        action = action.long()
        action_idx = action.unsqueeze(1)
        action_one_hot.scatter_(1, action_idx, 1)
        
        x = torch.cat([state, action_one_hot], dim=1)
        return self.network(x)
    
    def get_q_values(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        batch_size = state.size(0)
        q_values = torch.zeros(batch_size, self.action_dim, device=state.device)
        
        for action in range(self.action_dim):
            action_tensor = torch.full((batch_size,), action, dtype=torch.long, device=state.device)
            q_values[:, action] = self.forward(state, action_tensor).squeeze()
        
        return q_values

def choose_action(model, state, device):
    state_tensor = torch.FloatTensor(state).to(device)
    with torch.no_grad():
        q_values = model.get_q_values(state_tensor)
    action = torch.argmax(q_values).item()
    
    return action

device = torch.device("cuda")

model_path_with_offline = "Offline.pt"
model_path_without_offline = "Without_offline.pt"

use_offline_model = True
model_path = model_path_with_offline if use_offline_model else model_path_without_offline

env = gym.make('MountainCar-v0', render_mode='human')

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

model = DQN(state_dim, action_dim).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
print(f"Model loaded from {model_path}")

state, _ = env.reset()

end_episode = False
total_reward = 0
step = 0

print("Starting test episode...")
while not(end_episode):

    action = choose_action(model, state, device)
    next_state, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    
    print(f"Step {step}: State {state}, Action {action}, Reward {reward}")
    step += 1
    state = next_state
    end_episode = terminated or truncated
    
print(f"Episode finished with total reward: {total_reward}")

env.close()

pygame.display.quit()


