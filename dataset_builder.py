import json
import numpy as np
import os
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader

class TrajectoryDataset(Dataset):
    """轨迹数据集类"""
    
    def __init__(self, trajectories, sequence_length=10):
        self.trajectories = trajectories
        self.sequence_length = sequence_length
        self.samples = self._prepare_samples()
    
    def _prepare_samples(self):
        """准备训练样本"""
        samples = []
        
        for traj in self.trajectories:
            steps = traj['steps']
            if len(steps) < self.sequence_length:
                continue
            
            for i in range(len(steps) - self.sequence_length + 1):
                sequence = steps[i:i + self.sequence_length]
                
                # 提取状态序列
                states = [step['state'] for step in sequence]
                actions = [step['action'] for step in sequence[:-1]]
                rewards = [step['reward'] for step in sequence[:-1]]
                
                samples.append({
                    'states': np.array(states),
                    'actions': np.array(actions),
                    'rewards': np.array(rewards),
                    'episode_success': traj['success']
                })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'states': torch.FloatTensor(sample['states']),
            'actions': torch.FloatTensor(sample['actions']),
            'rewards': torch.FloatTensor(sample['rewards']),
            'success': torch.FloatTensor([sample['episode_success']])
        }

class DatasetBuilder:
    """数据集构建器"""
    
    def __init__(self):
        self.trajectory_files = []
        self.all_trajectories = []
    
    def add_trajectory_file(self, filename):
        """添加轨迹文件"""
        if os.path.exists(filename):
            self.trajectory_files.append(filename)
            return True
        return False
    
    def load_all_trajectories(self):
        """加载所有轨迹数据"""
        self.all_trajectories = []
        
        for filename in self.trajectory_files:
            try:
                with open(filename, 'r') as f:
                    data = json.load(f)
                
                trajectories = data.get('episodes', [])
                self.all_trajectories.extend(trajectories)
                print(f"Loaded {len(trajectories)} episodes from {filename}")
                
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        
        print(f"Total trajectories loaded: {len(self.all_trajectories)}")
    
    def analyze_dataset(self):
        """分析数据集统计信息"""
        if not self.all_trajectories:
            print("No trajectories loaded")
            return
        
        total_episodes = len(self.all_trajectories)
        successful_episodes = sum(1 for traj in self.all_trajectories if traj.get('success', False))
        
        episode_lengths = [traj.get('total_steps', 0) for traj in self.all_trajectories]
        episode_rewards = [traj.get('total_reward', 0.0) for traj in self.all_trajectories]
        
        stats = {
            'total_episodes': total_episodes,
            'successful_episodes': successful_episodes,
            'success_rate': successful_episodes / total_episodes if total_episodes > 0 else 0,
            'avg_episode_length': np.mean(episode_lengths),
            'std_episode_length': np.std(episode_lengths),
            'avg_episode_reward': np.mean(episode_rewards),
            'std_episode_reward': np.std(episode_rewards),
            'min_episode_length': np.min(episode_lengths),
            'max_episode_length': np.max(episode_lengths),
            'min_episode_reward': np.min(episode_rewards),
            'max_episode_reward': np.max(episode_rewards)
        }
        
        print("Dataset Statistics:")
        print(f"Total Episodes: {stats['total_episodes']}")
        print(f"Successful Episodes: {stats['successful_episodes']}")
        print(f"Success Rate: {stats['success_rate']:.2%}")
        print(f"Avg Episode Length: {stats['avg_episode_length']:.2f} ± {stats['std_episode_length']:.2f}")
        print(f"Avg Episode Reward: {stats['avg_episode_reward']:.2f} ± {stats['std_episode_reward']:.2f}")
        
        return stats
    
    def create_datasets(self, test_size=0.2, sequence_length=10):
        """创建训练和测试数据集"""
        if not self.all_trajectories:
            print("No trajectories loaded")
            return None, None
        
        # 分离成功和失败的轨迹
        successful_trajs = [traj for traj in self.all_trajectories if traj.get('success', False)]
        failed_trajs = [traj for traj in self.all_trajectories if not traj.get('success', False)]
        
        print(f"Successful trajectories: {len(successful_trajs)}")
        print(f"Failed trajectories: {len(failed_trajs)}")
        
        # 分别对成功和失败轨迹进行训练/测试分割
        if successful_trajs:
            succ_train, succ_test = train_test_split(successful_trajs, test_size=test_size, random_state=42)
        else:
            succ_train, succ_test = [], []
        
        if failed_trajs:
            fail_train, fail_test = train_test_split(failed_trajs, test_size=test_size, random_state=42)
        else:
            fail_train, fail_test = [], []
        
        # 合并训练和测试集
        train_trajectories = succ_train + fail_train
        test_trajectories = succ_test + fail_test
        
        # 创建数据集
        train_dataset = TrajectoryDataset(train_trajectories, sequence_length)
        test_dataset = TrajectoryDataset(test_trajectories, sequence_length)
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Testing samples: {len(test_dataset)}")
        
        return train_dataset, test_dataset
    
    def save_processed_dataset(self, train_dataset, test_dataset, output_dir):
        """保存处理后的数据集"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存训练集
        train_data = {
            'samples': [train_dataset[i] for i in range(len(train_dataset))],
            'metadata': {
                'num_samples': len(train_dataset),
                'sequence_length': train_dataset.sequence_length,
                'creation_time': datetime.now().isoformat()
            }
        }
        
        train_path = os.path.join(output_dir, 'train_dataset.json')
        with open(train_path, 'w') as f:
            json.dump(train_data, f, indent=2, default=self._numpy_to_list)
        
        # 保存测试集
        test_data = {
            'samples': [test_dataset[i] for i in range(len(test_dataset))],
            'metadata': {
                'num_samples': len(test_dataset),
                'sequence_length': test_dataset.sequence_length,
                'creation_time': datetime.now().isoformat()
            }
        }
        
        test_path = os.path.join(output_dir, 'test_dataset.json')
        with open(test_path, 'w') as f:
            json.dump(test_data, f, indent=2, default=self._numpy_to_list)
        
        print(f"Datasets saved to {output_dir}")
    
    def _numpy_to_list(self, obj):
        """转换numpy数组为列表（用于JSON序列化）"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif hasattr(obj, 'tolist'):
            return obj.tolist()
        return obj

# 使用示例
if __name__ == "__main__":
    builder = DatasetBuilder()
    
    # 添加轨迹文件
    trajectory_dir = "rl_trajectories"
    if os.path.exists(trajectory_dir):
        for filename in os.listdir(trajectory_dir):
            if filename.endswith('.json'):
                builder.add_trajectory_file(os.path.join(trajectory_dir, filename))
    
    # 加载和分析数据
    builder.load_all_trajectories()
    stats = builder.analyze_dataset()
    
    # 创建数据集
    train_dataset, test_dataset = builder.create_datasets()
    
    if train_dataset and test_dataset:
        # 保存数据集
        builder.save_processed_dataset(train_dataset, test_dataset, "processed_datasets")
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        print("Datasets ready for training!")