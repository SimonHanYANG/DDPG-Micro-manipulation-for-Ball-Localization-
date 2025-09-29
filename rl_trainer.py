# rl_trainer.py - 修复JSON序列化问题的完整版本

import torch
import numpy as np
import time
import os
import json
import logging
from datetime import datetime
from PyQt6.QtCore import QThread, pyqtSignal, QTimer, QMutex, QMutexLocker

from ddpg_agent import DDPGAgent
from rl_environment import BallCenteringEnvironment

logger = logging.getLogger(__name__)

class RLTrainer(QThread):
    """强化学习训练器 - 支持自动episode管理和测试"""
    
    # 信号定义
    training_status = pyqtSignal(str, str)  # message, type
    episode_completed = pyqtSignal(int, float, bool, dict)  # episode, reward, success, metrics
    training_metrics = pyqtSignal(dict)  # metrics
    ball_recovery_signal = pyqtSignal(int, bool)  # episode, success
    test_completed = pyqtSignal(dict)  # 测试完成信号
    test_step_update = pyqtSignal(int, dict)  # 测试步骤更新
    
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.mutex = QMutex()
        
        # 训练状态
        self.is_training = False
        self.is_testing = False
        self.should_stop = False
        self.paused = False
        
        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # 环境初始化
        self.env = BallCenteringEnvironment(main_window)
        
        # DDPG智能体初始化
        self.agent = DDPGAgent(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            max_action=self.env.max_action,
            device=self.device
        )
        
        # 训练参数
        self.max_episodes = 1000
        self.save_interval = 10  # 每10个episode保存一次
        self.eval_interval = 50   # 每50个episode评估一次
        
        # 自动episode管理参数
        self.auto_episode_reset = True
        self.max_episode_reset_attempts = 3
        
        # 存储路径
        self.checkpoint_dir = "rl_checkpoints"
        self.trajectory_dir = "rl_trajectories"
        self.test_results_dir = "test_results"
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.trajectory_dir, exist_ok=True)
        os.makedirs(self.test_results_dir, exist_ok=True)
        
        # 训练统计
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rate = []
        self.critic_losses = []
        self.actor_losses = []
        self.recovery_attempts = []
        
        # 测试统计
        self.test_results = []
        
        # 连接环境信号
        self.env.episode_finished.connect(self.on_episode_finished)
        self.env.ball_lost_signal.connect(self.on_ball_lost)
        self.env.episode_reset_signal.connect(self.on_episode_reset)
        
        # 评估模式
        self.evaluation_mode = False
    
    def _convert_to_serializable(self, obj):
        """将数据转换为JSON可序列化格式"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, bool):
            return bool(obj)
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        else:
            return obj

    def run(self):
        """主训练循环"""
        if self.is_testing:
            self.run_test_mode()
            return
            
        try:
            self.is_training = True
            self.should_stop = False
            
            # 尝试加载最新检查点
            latest_checkpoint = os.path.join(self.checkpoint_dir, "latest_checkpoint.pth")
            start_episode = 0
            
            if os.path.exists(latest_checkpoint):
                if self.agent.load_checkpoint(latest_checkpoint):
                    start_episode = self.agent.training_episodes
                    self.training_status.emit(f"Resumed training from episode {start_episode}", "info")
                else:
                    self.training_status.emit("Failed to load checkpoint, starting fresh", "warning")
            else:
                self.training_status.emit("Starting fresh training with automatic episode management", "info")
            
            # 设置环境自动恢复参数
            self.env.set_auto_recovery_params(enabled=True, max_lost_steps=10)
            
            # 训练循环
            for episode in range(start_episode, self.max_episodes):
                if self.should_stop:
                    break
                
                # 检查暂停
                while self.paused and not self.should_stop:
                    time.sleep(0.1)
                
                if self.should_stop:
                    break
                
                # 执行一个episode（支持自动重置和恢复）
                episode_reward, episode_length, success = self.run_episode_with_auto_management(episode)
                
                # 记录统计信息
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                
                # 计算成功率
                recent_episodes = min(50, len(self.episode_rewards))
                recent_success = sum(1 for i in range(-recent_episodes, 0) 
                                   if len(self.env.episode_trajectories) > abs(i) and 
                                   self.env.episode_trajectories[i]['success'])
                current_success_rate = recent_success / recent_episodes if recent_episodes > 0 else 0
                self.success_rate.append(current_success_rate)
                
                # 训练智能体
                if len(self.agent.replay_buffer) > self.agent.batch_size:
                    critic_loss, actor_loss = self.agent.train()
                    if critic_loss is not None:
                        self.critic_losses.append(critic_loss)
                        self.actor_losses.append(actor_loss)
                
                # 更新agent的训练episode数
                self.agent.training_episodes = episode + 1
                
                # 发送训练指标 - 使用正确的episode编号
                metrics = {
                    'episode': episode + 1,
                    'episode_reward': episode_reward,
                    'episode_length': episode_length,
                    'success': success,
                    'success_rate': current_success_rate,
                    'replay_buffer_size': len(self.agent.replay_buffer),
                    'critic_loss': self.critic_losses[-1] if self.critic_losses else 0,
                    'actor_loss': self.actor_losses[-1] if self.actor_losses else 0,
                    'recovery_attempts': len(self.recovery_attempts)
                }
                
                # 发送episode完成信号 - 关键修复
                self.episode_completed.emit(episode + 1, episode_reward, success, metrics)
                self.training_metrics.emit(metrics)
                
                # 保存检查点
                if (episode + 1) % self.save_interval == 0:
                    self.agent.save_checkpoint(self.checkpoint_dir, episode + 1)
                    
                    # 保存轨迹
                    trajectory_filename = os.path.join(
                        self.trajectory_dir, 
                        f"trajectories_episode_{episode + 1}.json"
                    )
                    self.env.save_trajectories(trajectory_filename)
                
                # 评估
                if (episode + 1) % self.eval_interval == 0:
                    self.evaluate_agent()
            
            # 训练完成后发送最终状态
            self.training_status.emit(f"Training completed successfully. Reached {self.max_episodes} episodes.", "info")
            
        except Exception as e:
            logger.error(f"Training error: {e}")
            self.training_status.emit(f"Training error: {str(e)}", "error")
        finally:
            self.is_training = False
            # 发送训练完成信号
            self.finished.emit()
    
    def run_test_mode(self):
        """运行测试模式"""
        try:
            self.training_status.emit("Starting model testing...", "info")
            
            # 执行多次测试
            test_episodes = getattr(self, 'test_episodes', 10)
            test_results = []
            
            for test_ep in range(test_episodes):
                if self.should_stop:
                    break
                
                self.training_status.emit(f"Running test episode {test_ep + 1}/{test_episodes}", "info")
                
                # 运行单次测试
                test_result = self.run_single_test(test_ep + 1)
                if test_result:
                    test_results.append(test_result)
                
                # 发送测试步骤更新 - 确保正确的进度
                self.test_step_update.emit(test_ep + 1, test_result if test_result else {})
                
                # 测试间隔
                if test_ep < test_episodes - 1:
                    time.sleep(1.0)
            
            # 计算测试统计
            test_summary = self.calculate_test_summary(test_results)
            
            # 保存测试结果
            self.save_test_results(test_results, test_summary)
            
            # 发送测试完成信号
            self.test_completed.emit(test_summary)
            
            self.training_status.emit(f"Model testing completed successfully. Finished {len(test_results)}/{test_episodes} tests.", "info")
            
        except Exception as e:
            logger.error(f"Testing error: {e}")
            self.training_status.emit(f"Testing error: {str(e)}", "error")
        finally:
            self.is_testing = False
            self.finished.emit()
    
    def run_single_test(self, test_episode):
        """运行单次测试"""
        try:
            # 重置环境 - 设置为测试模式，避免重复搜索
            self.env.in_test_mode = True
            state = self.env.reset()
            
            # 等待找到小球
            max_wait_time = 30  # 最大等待30秒
            wait_start = time.time()
            
            while time.time() - wait_start < max_wait_time:
                initial_ball_info = self.env.get_best_ball_position()
                if initial_ball_info is not None:
                    break
                time.sleep(0.1)
            
            if initial_ball_info is None:
                self.training_status.emit(f"Test {test_episode}: No ball found, skipping", "warning")
                self.env.in_test_mode = False
                return None
            
            # 记录初始状态
            initial_distance = initial_ball_info['distance_to_center']
            initial_position = initial_ball_info['position'].copy()
            initial_confidence = initial_ball_info['confidence']
            
            self.training_status.emit(
                f"Test {test_episode}: Ball found at distance {initial_distance:.1f}px, "
                f"confidence {initial_confidence:.3f}", "info"
            )
            
            # 测试episode
            step_count = 0
            episode_reward = 0
            max_test_steps = 200  # 限制测试步数
            trajectory = []
            
            start_time = time.time()
            
            while step_count < max_test_steps:
                if self.should_stop:
                    break
                
                # 选择动作（不添加噪声）
                action = self.agent.select_action(state, add_noise=False)
                
                # 执行动作
                next_state, reward, done, info = self.env.step(action)
                
                step_count += 1
                episode_reward += reward
                
                # 记录轨迹
                current_ball_info = self.env.get_best_ball_position()
                if current_ball_info:
                    trajectory.append({
                        'step': step_count,
                        'position': self._convert_to_serializable(current_ball_info['position']),
                        'distance_to_center': float(current_ball_info['distance_to_center']),
                        'confidence': float(current_ball_info['confidence']),
                        'action': self._convert_to_serializable(action),
                        'reward': float(reward)
                    })
                
                # 每10步输出进度
                if step_count % 10 == 0 and current_ball_info:
                    current_distance = current_ball_info['distance_to_center']
                    self.training_status.emit(
                        f"Test {test_episode}, Step {step_count}: Distance {current_distance:.1f}px", "info"
                    )
                
                state = next_state
                
                if done:
                    break
            
            end_time = time.time()
            
            # 计算最终状态
            final_ball_info = self.env.get_best_ball_position()
            if final_ball_info:
                final_distance = final_ball_info['distance_to_center']
                final_position = final_ball_info['position'].copy()
                final_confidence = final_ball_info['confidence']
            else:
                final_distance = float('inf')
                final_position = None
                final_confidence = 0.0
            
            # 计算测试指标
            distance_improvement = initial_distance - final_distance
            improvement_percentage = (distance_improvement / initial_distance) * 100 if initial_distance > 0 else 0
            
            success = info.get('reason') == 'success' if 'info' in locals() else False
            center_threshold = 30  # 像素
            near_center = final_distance < center_threshold
            
            test_result = {
                'test_episode': int(test_episode),
                'success': bool(success),
                'near_center': bool(near_center),
                'initial_distance': float(initial_distance),
                'final_distance': float(final_distance),
                'distance_improvement': float(distance_improvement),
                'improvement_percentage': float(improvement_percentage),
                'initial_position': self._convert_to_serializable(initial_position),
                'final_position': self._convert_to_serializable(final_position) if final_position is not None else None,
                'initial_confidence': float(initial_confidence),
                'final_confidence': float(final_confidence),
                'steps_taken': int(step_count),
                'episode_reward': float(episode_reward),
                'test_duration': float(end_time - start_time),
                'trajectory': trajectory,
                'termination_reason': str(info.get('reason', 'max_steps')) if 'info' in locals() else 'max_steps'
            }
            
            # 输出测试结果
            self.training_status.emit(
                f"Test {test_episode} Complete: "
                f"Success={success}, Distance: {initial_distance:.1f}→{final_distance:.1f}px "
                f"({improvement_percentage:+.1f}%), Steps={step_count}", "info"
            )
            
            # 重置测试模式
            self.env.in_test_mode = False
            
            return test_result
            
        except Exception as e:
            logger.error(f"Error in test episode {test_episode}: {e}")
            self.env.in_test_mode = False
            return None
    
    def calculate_test_summary(self, test_results):
        """计算测试摘要统计"""
        if not test_results:
            return {}
        
        # 基本统计
        total_tests = len(test_results)
        successful_tests = sum(1 for r in test_results if r['success'])
        near_center_tests = sum(1 for r in test_results if r['near_center'])
        
        # 距离统计
        initial_distances = [r['initial_distance'] for r in test_results]
        final_distances = [r['final_distance'] for r in test_results if r['final_distance'] != float('inf')]
        distance_improvements = [r['distance_improvement'] for r in test_results]
        improvement_percentages = [r['improvement_percentage'] for r in test_results]
        
        # 其他统计
        steps_taken = [r['steps_taken'] for r in test_results]
        episode_rewards = [r['episode_reward'] for r in test_results]
        test_durations = [r['test_duration'] for r in test_results]
        
        summary = {
            'test_metadata': {
                'test_time': datetime.now().isoformat(),
                'total_tests': int(total_tests),
                'model_episodes_trained': int(self.agent.training_episodes) if hasattr(self.agent, 'training_episodes') else 0
            },
            'success_metrics': {
                'success_rate': float(successful_tests / total_tests),
                'near_center_rate': float(near_center_tests / total_tests),
                'successful_tests': int(successful_tests),
                'near_center_tests': int(near_center_tests)
            },
            'distance_metrics': {
                'avg_initial_distance': float(np.mean(initial_distances)),
                'avg_final_distance': float(np.mean(final_distances)) if final_distances else float('inf'),
                'avg_distance_improvement': float(np.mean(distance_improvements)),
                'avg_improvement_percentage': float(np.mean(improvement_percentages)),
                'best_improvement': float(max(distance_improvements)) if distance_improvements else 0.0,
                'worst_improvement': float(min(distance_improvements)) if distance_improvements else 0.0
            },
            'performance_metrics': {
                'avg_steps': float(np.mean(steps_taken)),
                'avg_reward': float(np.mean(episode_rewards)),
                'avg_duration': float(np.mean(test_durations)),
                'total_duration': float(sum(test_durations))
            },
            'detailed_results': test_results
        }
        
        return summary
    
    def save_test_results(self, test_results, test_summary):
        """保存测试结果"""
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = os.path.join(self.test_results_dir, f"test_results_{timestamp}.json")
            
            # 确保所有数据可序列化
            serializable_summary = self._convert_to_serializable(test_summary)
            
            with open(filename, 'w') as f:
                json.dump(serializable_summary, f, indent=2, ensure_ascii=False)
            
            self.training_status.emit(f"Test results saved: {filename}", "info")
            
        except Exception as e:
            logger.error(f"Error saving test results: {e}")
    
    # 其余方法保持不变...
    def run_episode_with_auto_management(self, episode):
        """运行一个带自动管理的训练episode"""
        max_reset_attempts = self.max_episode_reset_attempts
        reset_attempt = 0
        
        while reset_attempt < max_reset_attempts:
            try:
                episode_reward, episode_length, success = self.run_episode(episode, reset_attempt)
                
                # 如果episode成功完成（无论成功失败），返回结果
                if episode_length > 0 or success:
                    return episode_reward, episode_length, success
                
                # 如果episode失败（例如无法找到球），尝试重置
                reset_attempt += 1
                if reset_attempt < max_reset_attempts:
                    self.training_status.emit(
                        f"Episode {episode + 1} failed, attempting reset {reset_attempt}/{max_reset_attempts}", 
                        "warning"
                    )
                    time.sleep(1.0)  # 等待1秒后重试
                
            except Exception as e:
                logger.error(f"Episode {episode + 1} attempt {reset_attempt + 1} failed: {e}")
                reset_attempt += 1
        
        # 如果所有重置尝试都失败，返回失败结果
        self.training_status.emit(f"Episode {episode + 1} failed after {max_reset_attempts} attempts", "error")
        return 0.0, 0, False
    
    def run_episode(self, episode, reset_attempt=0):
        """运行一个训练episode"""
        try:
            # 重置环境（包含自动球搜索）
            state = self.env.reset()
            episode_reward = 0
            episode_length = 0
            
            # 等待YOLO检测到小球（环境重置时已处理）
            initial_ball_info = self.env.get_best_ball_position()
            if initial_ball_info is None:
                # 如果重置后仍然没有球，返回失败
                self.training_status.emit(f"Episode {episode + 1}: No ball after reset, episode failed", "warning")
                return 0.0, 0, False
            
            # 记录初始目标信息
            initial_distance = initial_ball_info['distance_to_center']
            self.training_status.emit(
                f"Episode {episode + 1}{f' (attempt {reset_attempt + 1})' if reset_attempt > 0 else ''}: "
                f"Target confidence: {initial_ball_info['confidence']:.3f}, "
                f"Initial distance: {initial_distance:.1f}px", "info"
            )
            
            step_count = 0
            last_progress_report = 0
            
            while True:
                if self.should_stop:
                    break
                
                try:
                    # 选择动作
                    action = self.agent.select_action(state, add_noise=True)
                    
                    # 执行动作
                    next_state, reward, done, info = self.env.step(action)
                    
                    # 存储经验
                    self.agent.store_transition(state, action, reward, next_state, done)
                    
                    state = next_state
                    episode_reward += float(reward)
                    episode_length += 1
                    step_count += 1
                    
                    # 每20步输出一次进度信息
                    if step_count - last_progress_report >= 20:
                        current_ball_info = self.env.get_best_ball_position()
                        if current_ball_info:
                            current_distance = current_ball_info['distance_to_center']
                            self.training_status.emit(
                                f"Episode {episode + 1}, Step {step_count}: "
                                f"Distance: {current_distance:.1f}px, "
                                f"Reward: {reward:.2f}, "
                                f"Lost count: {info.get('ball_lost_count', 0)}", "info"
                            )
                        last_progress_report = step_count
                    
                    # 处理特殊情况
                    if info.get('reason') == 'ball_recovered':
                        self.training_status.emit(f"Ball recovered at step {step_count}", "info")
                        self.recovery_attempts.append(episode)
                        self.ball_recovery_signal.emit(episode, True)
                    
                    if done:
                        break
                        
                except Exception as e:
                    logger.error(f"Error in episode step: {e}")
                    done = True
                    info = {'reason': 'step_error', 'error': str(e)}
                    break
            
            success = info.get('reason') == 'success' if 'info' in locals() else False
            
            # 输出episode总结
            final_ball_info = self.env.get_best_ball_position()
            final_distance = final_ball_info['distance_to_center'] if final_ball_info else float('inf')
            
            episode_summary = (
                f"Episode {episode + 1} Complete: "
                f"Reward={episode_reward:.2f}, Length={episode_length}, "
                f"Success={success}, Final distance: {final_distance:.1f}px"
            )
            
            if self.env.current_trajectory.get('recovery_triggered', False):
                episode_summary += " [Recovery used]"
            
            self.training_status.emit(episode_summary, "info")
            
            return float(episode_reward), int(episode_length), bool(success)
            
        except Exception as e:
            logger.error(f"Error in run_episode: {e}")
            return 0.0, 0, False
    
    def evaluate_agent(self, num_episodes=5):
        """评估智能体性能"""
        self.training_status.emit("Starting evaluation...", "info")
        
        eval_rewards = []
        eval_successes = []
        eval_recovery_count = 0
        
        # 评估模式
        self.evaluation_mode = True
        
        for eval_ep in range(num_episodes):
            if self.should_stop:
                break
            
            try:
                state = self.env.reset()
                episode_reward = 0
                
                # 等待检测到小球
                initial_ball_info = self.env.get_best_ball_position()
                if initial_ball_info is None:
                    continue
                
                step_count = 0
                while step_count < 200:  # 限制评估episode长度
                    if self.should_stop:
                        break
                    
                    action = self.agent.select_action(state, add_noise=False)
                    next_state, reward, done, info = self.env.step(action)
                    
                    state = next_state
                    episode_reward += reward
                    step_count += 1
                    
                    if info.get('reason') == 'ball_recovered':
                        eval_recovery_count += 1
                    
                    if done:
                        break
                
                eval_rewards.append(episode_reward)
                eval_successes.append(info.get('reason') == 'success')
                
            except Exception as e:
                logger.error(f"Evaluation episode error: {e}")
                continue
        
        # 恢复训练模式
        self.evaluation_mode = False
        
        if eval_rewards:
            avg_reward = np.mean(eval_rewards)
            success_rate = np.mean(eval_successes)
            
            eval_summary = (
                f"Evaluation: Avg Reward={avg_reward:.2f}, "
                f"Success Rate={success_rate:.2f}, "
                f"Recovery used: {eval_recovery_count} times"
            )
            self.training_status.emit(eval_summary, "info")
    
    def on_ball_lost(self):
        """处理球丢失信号"""
        if not self.evaluation_mode and not self.is_testing:
            self.training_status.emit("Ball lost detected, attempting recovery...", "warning")
    
    def on_episode_reset(self, episode_num):
        """处理episode重置信号"""
        if not self.is_testing:
            self.training_status.emit(f"Episode {episode_num} reset, searching for ball...", "info")
    
    def start_training(self, max_episodes=1000):
        """开始训练"""
        with QMutexLocker(self.mutex):
            if self.is_training or self.is_testing:
                self.training_status.emit("Training or testing already in progress", "warning")
                return
            
            self.max_episodes = max_episodes
            self.should_stop = False
            self.paused = False
            self.is_testing = False
        
        self.start()
    
    def start_testing(self, test_episodes=10):
        """开始测试"""
        with QMutexLocker(self.mutex):
            if self.is_training or self.is_testing:
                self.training_status.emit("Training or testing already in progress", "warning")
                return
            
            self.test_episodes = test_episodes
            self.should_stop = False
            self.paused = False
            self.is_testing = True
        
        self.start()
    
    def stop_training(self):
        """停止训练或测试"""
        with QMutexLocker(self.mutex):
            self.should_stop = True
            self.paused = False
        
        mode = "testing" if self.is_testing else "training"
        self.training_status.emit(f"Stopping {mode}...", "info")
        self.wait(5000)  # 等待最多5秒
    
    def pause_training(self):
        """暂停训练"""
        with QMutexLocker(self.mutex):
            self.paused = True
        
        mode = "testing" if self.is_testing else "training"
        self.training_status.emit(f"{mode.capitalize()} paused", "info")
    
    def resume_training(self):
        """恢复训练"""
        with QMutexLocker(self.mutex):
            self.paused = False
        
        mode = "testing" if self.is_testing else "training"
        self.training_status.emit(f"{mode.capitalize()} resumed", "info")
    
    def on_episode_finished(self, episode, reward, success):
        """处理episode完成信号"""
        # 这个方法由环境的信号触发
        pass
    
    def save_training_data(self):
        """保存训练数据"""
        try:
            training_data = {
                'metadata': {
                    'save_time': datetime.now().isoformat(),
                    'total_episodes': len(self.episode_rewards),
                    'device': str(self.device),
                    'auto_episode_management': True,
                    'recovery_attempts': len(self.recovery_attempts)
                },
                'episode_rewards': [float(r) for r in self.episode_rewards],
                'episode_lengths': [int(l) for l in self.episode_lengths],
                'success_rate': [float(sr) for sr in self.success_rate],
                'critic_losses': [float(cl) for cl in self.critic_losses],
                'actor_losses': [float(al) for al in self.actor_losses],
                'recovery_episodes': [int(ep) for ep in self.recovery_attempts]
            }
            
            filename = os.path.join(self.checkpoint_dir, "training_data.json")
            
            # 确保目录存在
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            
            with open(filename, 'w') as f:
                json.dump(training_data, f, indent=2, ensure_ascii=False)
            
            self.training_status.emit(f"Training data saved to {filename}", "info")
            
        except Exception as e:
            logger.error(f"Error saving training data: {e}")
            self.training_status.emit(f"Failed to save training data: {str(e)}", "error")
    
    # 新增方法：设置自动episode管理参数
    def set_auto_episode_params(self, enabled=True, max_attempts=3):
        """设置自动episode管理参数"""
        self.auto_episode_reset = enabled
        self.max_episode_reset_attempts = max_attempts
        logger.info(f"Auto episode management: {'enabled' if enabled else 'disabled'}, max attempts: {max_attempts}")