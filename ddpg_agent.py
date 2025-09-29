# ddpg_agent.py - 更新以适应新的状态维度

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
import os
import json
from datetime import datetime

class ReplayBuffer:
    """经验回放缓冲区"""
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        # 确保所有数据都转换为numpy数组
        if hasattr(state, 'cpu'):
            state = state.cpu().numpy()
        if hasattr(action, 'cpu'):
            action = action.cpu().numpy()
        if hasattr(next_state, 'cpu'):
            next_state = next_state.cpu().numpy()
        
        state = np.array(state, dtype=np.float32)
        action = np.array(action, dtype=np.float32)
        reward = float(reward)
        next_state = np.array(next_state, dtype=np.float32)
        done = bool(done)
        
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

class OUNoise:
    """Ornstein-Uhlenbeck噪声"""
    def __init__(self, size, mu=0., theta=0.15, sigma=0.2):
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.state = self.mu.copy()

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state

class Actor(nn.Module):
    """Actor网络 - 更新以适应新的状态维度（12维）"""
    def __init__(self, state_dim, action_dim, max_action, hidden_dim=256):
        super(Actor, self).__init__()
        self.max_action = max_action
        
        # 网络结构 - 针对12维状态优化
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim//2)
        self.fc4 = nn.Linear(hidden_dim//2, action_dim)
        
        self.dropout = nn.Dropout(0.1)
        
        # 权重初始化
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.constant_(m.bias, 0)
        
    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = torch.tanh(self.fc4(x))
        
        # 确保max_action是tensor且在正确设备上
        if isinstance(self.max_action, np.ndarray):
            max_action_tensor = torch.FloatTensor(self.max_action).to(x.device)
        else:
            max_action_tensor = self.max_action
            
        return x * max_action_tensor

class Critic(nn.Module):
    """Critic网络 - 更新以适应新的状态维度（12维）"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        
        # Q网络 - 针对12维状态优化
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim//2)
        self.fc4 = nn.Linear(hidden_dim//2, 1)
        
        self.dropout = nn.Dropout(0.1)
        
        # 权重初始化
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.constant_(m.bias, 0)
        
    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        q_value = self.fc4(x)
        return q_value

class DDPGAgent:
    """DDPG智能体 - 针对增强环境优化"""
    def __init__(self, state_dim, action_dim, max_action, device, lr_actor=1e-4, lr_critic=1e-3):
        self.device = device
        
        # 确保max_action是numpy数组
        if hasattr(max_action, 'cpu'):
            self.max_action = max_action.cpu().numpy()
        else:
            self.max_action = np.array(max_action, dtype=np.float32)
        
        # 网络初始化
        self.actor = Actor(state_dim, action_dim, self.max_action).to(device)
        self.actor_target = Actor(state_dim, action_dim, self.max_action).to(device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # 复制参数到目标网络
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # 经验回放和噪声
        self.replay_buffer = ReplayBuffer()
        self.noise = OUNoise(action_dim, sigma=0.3)  # 增加探索噪声
        
        # 超参数 - 针对ball centering任务调优
        self.batch_size = 64
        self.gamma = 0.99
        self.tau = 0.005
        
        # 训练统计
        self.total_steps = 0
        self.training_episodes = 0
        
    def select_action(self, state, add_noise=True):
        """选择动作 - 支持边界感知"""
        # 确保state是numpy数组
        if hasattr(state, 'cpu'):
            state = state.cpu().numpy()
        state = np.array(state, dtype=np.float32)
        
        state_tensor = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor)
            action = action.cpu().numpy().flatten()
        
        if add_noise:
            noise = self.noise.sample()
            
            # 根据边界距离调整噪声强度
            if len(state) >= 12:  # 确保状态包含边界信息
                boundary_x = state[10]  # 到x边界的距离
                boundary_y = state[11]  # 到y边界的距离
                min_boundary_dist = min(boundary_x, boundary_y)
                
                # 如果接近边界，减少噪声以避免越界
                boundary_factor = max(0.1, min_boundary_dist)
                noise_scale = 0.3 * boundary_factor
            else:
                # 根据状态调整噪声强度 - 距离中心越远，噪声越大
                distance_factor = abs(state[0]) + abs(state[1])  # 归一化距离
                noise_scale = 0.3 + 0.5 * min(distance_factor, 1.0)
            
            action = np.clip(action + noise_scale * noise, -self.max_action, self.max_action)
        
        return action.astype(np.float32)
    
    def store_transition(self, state, action, reward, next_state, done):
        """存储经验"""
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.total_steps += 1
    
    def train(self):
        """训练网络"""
        if len(self.replay_buffer) < self.batch_size:
            return None, None
        
        # 采样经验
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)
        
        # 转换为tensor
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).to(self.device)
        
        # 训练Critic
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_q = self.critic_target(next_state, next_action)
            target_q = reward.unsqueeze(1) + (1 - done.unsqueeze(1)) * self.gamma * target_q
        
        current_q = self.critic(state, action)
        critic_loss = F.mse_loss(current_q, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # 训练Actor
        actor_loss = -self.critic(state, self.actor(state)).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # 软更新目标网络
        self.soft_update(self.actor_target, self.actor)
        self.soft_update(self.critic_target, self.critic)
        
        return critic_loss.item(), actor_loss.item()
    
    def soft_update(self, target, source):
        """软更新目标网络"""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.tau) + param.data * self.tau)
    
    def save_checkpoint(self, checkpoint_dir, episode):
        """保存检查点"""
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # 准备经验回放缓冲区数据（转换为可序列化格式）
        replay_buffer_data = []
        for item in list(self.replay_buffer.buffer):
            state, action, reward, next_state, done = item
            replay_buffer_data.append({
                'state': state.tolist(),
                'action': action.tolist(),
                'reward': float(reward),
                'next_state': next_state.tolist(),
                'done': bool(done)
            })
        
        checkpoint = {
            'episode': episode,
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'training_episodes': self.training_episodes,
            'replay_buffer_data': replay_buffer_data,
            'max_action': self.max_action.tolist()
        }
        
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_episode_{episode}.pth")
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最新检查点
        latest_path = os.path.join(checkpoint_dir, "latest_checkpoint.pth")
        torch.save(checkpoint, latest_path)
        
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint not found: {checkpoint_path}")
            return False
        
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
            
            # 恢复训练状态
            self.total_steps = checkpoint.get('total_steps', 0)
            self.training_episodes = checkpoint.get('training_episodes', 0)
            
            # 恢复经验回放缓冲区
            if 'replay_buffer_data' in checkpoint:
                self.replay_buffer.buffer.clear()
                for item_data in checkpoint['replay_buffer_data']:
                    state = np.array(item_data['state'], dtype=np.float32)
                    action = np.array(item_data['action'], dtype=np.float32)
                    reward = float(item_data['reward'])
                    next_state = np.array(item_data['next_state'], dtype=np.float32)
                    done = bool(item_data['done'])
                    self.replay_buffer.buffer.append((state, action, reward, next_state, done))
            
            # 更新目标网络
            self.actor_target.load_state_dict(self.actor.state_dict())
            self.critic_target.load_state_dict(self.critic.state_dict())
            
            print(f"Checkpoint loaded: {checkpoint_path}")
            print(f"Resumed from episode {checkpoint['episode']}, total steps: {self.total_steps}")
            return True
            
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return False