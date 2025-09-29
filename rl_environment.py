# rl_environment.py - 优化版本，包含正确的安全限制计算和立即终止机制

import os
import numpy as np
import time
import cv2
import json
from datetime import datetime
from PyQt6.QtCore import QObject, pyqtSignal
import logging

logger = logging.getLogger(__name__)

class AdaptiveReward:
    """自适应奖励计算器"""
    def __init__(self):
        self.previous_distances = []
        self.strategy_switch_threshold = 3  # 连续3步远离就切换策略
        self.distance_history_size = 5
        
    def update_distance_history(self, distance_to_center):
        """更新距离历史"""
        self.previous_distances.append(distance_to_center)
        if len(self.previous_distances) > self.distance_history_size:
            self.previous_distances.pop(0)
    
    def calculate_adaptive_bonus(self, distance_to_center):
        """计算自适应奖励加成"""
        if len(self.previous_distances) < 3:
            return 0.0
        
        # 检查是否在远离目标
        recent_trend = self.previous_distances[-1] - self.previous_distances[-3]
        
        if recent_trend > 10:  # 距离增加超过10像素，正在远离
            # 策略切换：增加回中心的奖励权重
            center_attraction_bonus = -2.0 * (distance_to_center / 100)
            return center_attraction_bonus
        elif recent_trend < -5:  # 距离减少，正在接近
            # 鼓励继续当前策略
            approach_bonus = 1.0
            return approach_bonus
        
        return 0.0
    
    def reset(self):
        """重置距离历史"""
        self.previous_distances = []

class BallCenteringEnvironment(QObject):
    """小球定位强化学习环境 - 优化版"""
    
    # 信号定义
    episode_finished = pyqtSignal(int, float, bool)  # episode, reward, success
    step_finished = pyqtSignal(int, dict)  # step, info
    target_center_signal = pyqtSignal(int, int)  # 发送图片中心位置信号
    ball_lost_signal = pyqtSignal()  # 小球丢失信号
    episode_reset_signal = pyqtSignal(int)  # episode重置信号
    safety_boundary_signal = pyqtSignal(list)  # 发送安全边界坐标信号
    
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.stage_thread = main_window.stage_thread
        self.yolo_thread = main_window.yolo_thread
        
        # 环境参数
        self.image_width = 1600
        self.image_height = 1200
        self.center_x = self.image_width // 2
        self.center_y = self.image_height // 2
        
        # 状态维度
        self.state_dim = 12  # 增加2个维度用于边界信息
        self.action_dim = 2
        
        # 动作限制 (微米)
        self.max_stage_step = 50.0
        self.max_action = np.array([self.max_stage_step, self.max_stage_step])
        
        # 安全限制 - 新的实现方式
        self.safe_range_microns = 1000.0  # 安全范围：中心点±1000微米
        self.safety_margin = 50.0  # 安全余量，用于警告
        
        # ball_free类别ID
        self.ball_free_class_id = 1
        
        # 目标选择相关
        self.target_ball_info = None
        self.min_confidence_threshold = 0.3
        
        # 自动恢复相关参数
        self.ball_lost_count = 0
        self.max_ball_lost_steps = 10  # 连续丢失N步后触发恢复
        self.auto_recovery_enabled = True
        self.recovery_patterns = self._generate_recovery_patterns()
        self.current_recovery_step = 0
        self.in_recovery_mode = False
        
        # Episode管理和多样化起始位置
        self.episode_start_positions = []  # 记录每个episode的起始位置
        self.training_phase = "initial"  # initial, intermediate, advanced
        self.phase_transition_episodes = [1000, 2000]  # 阶段转换的episode数
        
        # 轨迹记录 - 需要在reset()之前初始化
        self.trajectory_data = []
        self.episode_trajectories = []
        
        # 环境状态初始化
        self.step_count = 0
        self.episode_reward = 0.0
        self.stable_count = 0
        self.max_steps = 500
        
        # 状态初始化
        self.current_state = np.zeros(self.state_dim, dtype=np.float32)
        self.prev_ball_pos = None
        self.ball_velocity = np.array([0.0, 0.0], dtype=np.float32)

        # 添加测试模式标志
        self.in_test_mode = False
        self.ball_search_completed = False
        
        # 自适应奖励系统
        self.adaptive_reward = AdaptiveReward()
        
        # 安全限制相关 - 新增
        self.stage_center_pos = None  # 对应图片中心的stage坐标
        self.image_to_stage_scale = None  # 图像到stage的转换比例
        self.safety_boundaries_image = None  # 图像坐标系中的安全边界
        
        # 获取初始stage位置和计算安全限制
        self._initialize_safety_system()
        
        # 发送图片中心位置信号（用于显示红色圆圈）
        self.target_center_signal.emit(self.center_x, self.center_y)
        
        # 初始化轨迹记录
        self.current_trajectory = {
            'episode_id': int(time.time()),
            'start_time': datetime.now().isoformat(),
            'steps': [],
            'total_reward': 0.0,
            'success': False,
            'initial_stage_pos': self.stage_center_pos if self.stage_center_pos else (0.0, 0.0),
            'recovery_triggered': False
        }
    
    def _initialize_safety_system(self):
        """初始化安全系统，计算stage中心位置和安全边界"""
        try:
            # 获取当前stage位置
            if self.stage_thread.stage:
                current_stage_pos = self.stage_thread.stage.get_xy_position()
                logger.info(f"Current stage position: {current_stage_pos}")
            else:
                logger.warning("Stage not available, using default position")
                current_stage_pos = (0.0, 0.0)
            
            # 获取校准信息来计算图像中心对应的stage坐标
            if (hasattr(self.stage_thread, 'transformation_matrix') and 
                self.stage_thread.transformation_matrix and
                hasattr(self.stage_thread, 'reference_point') and
                self.stage_thread.reference_point):
                
                # 使用校准数据计算图像中心对应的stage位置
                ref_img_x, ref_img_y = self.stage_thread.reference_point
                
                # 计算从参考点到图像中心的偏移（像素）
                dx_pixels = self.center_x - ref_img_x
                dy_pixels = self.center_y - ref_img_y
                
                # 转换为stage坐标偏移（微米）
                x_scale = self.stage_thread.transformation_matrix['x_scale']
                y_scale = self.stage_thread.transformation_matrix['y_scale']
                
                dx_microns = dx_pixels * x_scale
                dy_microns = dy_pixels * y_scale
                
                # 计算图像中心对应的stage坐标
                # 注意：stage的y轴可能与图像y轴方向相反
                self.stage_center_pos = (
                    current_stage_pos[0] + dx_microns,
                    current_stage_pos[1] - dy_microns  # 图像y轴向下，stage y轴向上
                )
                
                self.image_to_stage_scale = (x_scale, y_scale)
                
                logger.info(f"Calculated stage center position: {self.stage_center_pos}")
                logger.info(f"Image to stage scale: {self.image_to_stage_scale}")
                
            else:
                # 如果没有校准数据，使用当前位置作为中心
                logger.warning("No calibration data available, using current position as center")
                self.stage_center_pos = current_stage_pos
                # 使用默认比例（2x目标镜的典型值）
                self.image_to_stage_scale = (2.25, 2.25)  # 微米每像素
            
            # 计算安全边界在图像坐标系中的位置
            self._calculate_safety_boundaries_in_image()
            
        except Exception as e:
            logger.error(f"Failed to initialize safety system: {e}")
            # 使用默认值
            self.stage_center_pos = (0.0, 0.0)
            self.image_to_stage_scale = (2.25, 2.25)
            self._calculate_safety_boundaries_in_image()
    
    def _calculate_safety_boundaries_in_image(self):
        """计算安全边界在图像坐标系中的位置"""
        try:
            if self.image_to_stage_scale is None:
                return
            
            x_scale, y_scale = self.image_to_stage_scale
            
            # 安全范围在图像中的大小（像素）
            safe_width_pixels = self.safe_range_microns / x_scale
            safe_height_pixels = self.safe_range_microns / y_scale
            
            # 安全边界的图像坐标
            left = max(0, self.center_x - safe_width_pixels // 2)
            right = min(self.image_width, self.center_x + safe_width_pixels // 2)
            top = max(0, self.center_y - safe_height_pixels // 2)
            bottom = min(self.image_height, self.center_y + safe_height_pixels // 2)
            
            # 存储安全边界
            self.safety_boundaries_image = {
                'left': int(left),
                'right': int(right),
                'top': int(top),
                'bottom': int(bottom),
                'center_x': self.center_x,
                'center_y': self.center_y
            }
            
            # 发送安全边界信号给UI显示
            boundary_rect = [
                int(left), int(top), 
                int(right - left), int(bottom - top)
            ]
            self.safety_boundary_signal.emit(boundary_rect)
            
            logger.info(f"Safety boundaries in image: {self.safety_boundaries_image}")
            
        except Exception as e:
            logger.error(f"Failed to calculate safety boundaries: {e}")
    
    def _generate_recovery_patterns(self):
        """生成小球恢复搜索模式"""
        patterns = []
        
        # 螺旋搜索模式
        spiral_steps = [
            (50, 0), (0, 50), (-50, 0), (-50, 0), (0, -50), (0, -50),
            (100, 0), (100, 0), (0, 100), (0, 100), (-100, 0), (-100, 0),
            (0, -100), (0, -100), (150, 0), (0, 150), (-150, 0), (0, -150)
        ]
        patterns.extend(spiral_steps)
        
        # 网格搜索模式
        grid_steps = []
        for dx in [-200, -100, 0, 100, 200]:
            for dy in [-150, -75, 0, 75, 150]:
                if dx != 0 or dy != 0:
                    grid_steps.append((dx, dy))
        patterns.extend(grid_steps)
        
        return patterns
    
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
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        else:
            return obj
    
    def _determine_training_phase(self, episode_count):
        """确定当前训练阶段"""
        if episode_count < self.phase_transition_episodes[0]:
            return "initial"
        elif episode_count < self.phase_transition_episodes[1]:
            return "intermediate"
        else:
            return "advanced"
    
    def _move_to_random_safe_position(self):
        """移动到安全范围内的随机位置"""
        try:
            if self.stage_center_pos is None:
                return
            
            # 在安全范围内随机选择位置
            random_x = np.random.uniform(
                self.stage_center_pos[0] - self.safe_range_microns + self.safety_margin,
                self.stage_center_pos[0] + self.safe_range_microns - self.safety_margin
            )
            random_y = np.random.uniform(
                self.stage_center_pos[1] - self.safe_range_microns + self.safety_margin,
                self.stage_center_pos[1] + self.safe_range_microns - self.safety_margin
            )
            
            # 移动到新位置
            if hasattr(self.stage_thread, 'stage') and self.stage_thread.stage:
                self.stage_thread.stage.move_xy_to_absolute(random_x, random_y)
                time.sleep(0.5)  # 等待移动完成
                logger.info(f"Moved to random safe position: ({random_x:.1f}, {random_y:.1f})")
                
        except Exception as e:
            logger.error(f"Failed to move to random safe position: {e}")
    
    def _move_to_center_position(self):
        """移动到中心位置"""
        try:
            if self.stage_center_pos is None:
                return
                
            if hasattr(self.stage_thread, 'stage') and self.stage_thread.stage:
                self.stage_thread.stage.move_xy_to_absolute(
                    self.stage_center_pos[0], 
                    self.stage_center_pos[1]
                )
                time.sleep(0.5)  # 等待移动完成
                logger.info("Moved to center position")
                
        except Exception as e:
            logger.error(f"Failed to move to center position: {e}")
    
    def reset(self):
        """重置环境 - 支持多样化起始位置"""
        self.step_count = 0
        self.episode_reward = 0.0
        self.stable_count = 0
        self.max_steps = 500
        
        # 重置球丢失计数和恢复状态
        self.ball_lost_count = 0
        self.current_recovery_step = 0
        self.in_recovery_mode = False
        
        # 重置自适应奖励系统
        self.adaptive_reward.reset()
        
        # 状态初始化
        self.current_state = np.zeros(self.state_dim, dtype=np.float32)
        self.prev_ball_pos = None
        self.ball_velocity = np.array([0.0, 0.0], dtype=np.float32)
        self.target_ball_info = None
        
        # 确定训练阶段和起始位置策略
        episode_count = len(self.episode_trajectories)
        self.training_phase = self._determine_training_phase(episode_count)
        
        # 多样化起始位置策略
        if not self.in_test_mode:
            if self.training_phase == "initial":
                # 初期训练：80%使用中心位置，20%使用轻微随机位置
                if np.random.random() < 0.8:
                    self._move_to_center_position()
                else:
                    self._move_to_random_safe_position()
            elif self.training_phase == "intermediate":
                # 中期训练：50%使用中心位置，50%使用随机位置
                if np.random.random() < 0.5:
                    self._move_to_center_position()
                else:
                    self._move_to_random_safe_position()
            else:  # advanced
                # 后期训练：20%使用中心位置，80%使用随机位置
                if np.random.random() < 0.2:
                    self._move_to_center_position()
                else:
                    self._move_to_random_safe_position()
        
        # 获取当前stage位置
        current_stage_pos = self.stage_center_pos
        if self.stage_thread.stage:
            try:
                current_stage_pos = self.stage_thread.stage.get_xy_position()
            except Exception as e:
                logger.warning(f"Could not get current stage position: {e}")
        
        # 发送episode重置信号
        episode_num = len(self.episode_trajectories) + 1
        self.episode_reset_signal.emit(episode_num)
        
        # 发送图片中心位置信号
        self.target_center_signal.emit(self.center_x, self.center_y)
        
        # 清空轨迹
        self.current_trajectory = {
            'episode_id': int(time.time()),
            'start_time': datetime.now().isoformat(),
            'steps': [],
            'total_reward': 0.0,
            'success': False,
            'initial_stage_pos': current_stage_pos,
            'recovery_triggered': False,
            'training_phase': self.training_phase
        }
        
        # 只在非测试模式或球搜索未完成时执行搜索
        if not self.in_test_mode or not self.ball_search_completed:
            self._ensure_ball_in_view()
            if self.in_test_mode:
                self.ball_search_completed = True
        
        return self.get_state()
    
    def _ensure_ball_in_view(self):
        """确保视野中有小球，如果没有则自动搜索"""
        # 首先检查是否已有小球
        ball_info = self.get_best_ball_position()
        if ball_info is not None:
            logger.info(f"Ball already in view with confidence {ball_info['confidence']:.3f}")
            return True
        
        logger.info("Ensuring ball is in view...")
        
        max_search_attempts = 50
        search_count = 0
        
        while search_count < max_search_attempts:
            ball_info = self.get_best_ball_position()
            if ball_info is not None:
                logger.info(f"Ball found with confidence {ball_info['confidence']:.3f}")
                return True
            
            # 执行搜索移动
            if search_count < len(self.recovery_patterns):
                dx, dy = self.recovery_patterns[search_count]
                try:
                    if hasattr(self.stage_thread, 'request_move_xy_relative'):
                        self.stage_thread.request_move_xy_relative(float(dx), float(dy))
                        time.sleep(0.3)  # 等待移动完成
                        logger.info(f"Search move {search_count + 1}: ({dx}, {dy}) μm")
                except Exception as e:
                    logger.error(f"Search move error: {e}")
            
            search_count += 1
            time.sleep(0.1)  # 短暂等待检测更新
        
        logger.warning("Could not find ball after search, episode may start without target")
        return False
    
    def _auto_recover_ball(self):
        """自动恢复丢失的小球"""
        if not self.auto_recovery_enabled or self.in_recovery_mode:
            return False
        
        logger.info("Starting automatic ball recovery...")
        self.in_recovery_mode = True
        self.current_trajectory['recovery_triggered'] = True
        
        # 尝试恢复模式
        recovery_success = False
        max_recovery_steps = min(20, len(self.recovery_patterns))
        
        for step in range(max_recovery_steps):
            if self.current_recovery_step >= len(self.recovery_patterns):
                self.current_recovery_step = 0
            
            dx, dy = self.recovery_patterns[self.current_recovery_step]
            
            try:
                # 执行恢复移动
                if hasattr(self.stage_thread, 'request_move_xy_relative'):
                    self.stage_thread.request_move_xy_relative(float(dx), float(dy))
                    time.sleep(0.2)
                
                # 检查是否找到小球
                ball_info = self.get_best_ball_position()
                if ball_info is not None:
                    logger.info(f"Ball recovered at step {step + 1} with confidence {ball_info['confidence']:.3f}")
                    recovery_success = True
                    break
                
                self.current_recovery_step += 1
                
            except Exception as e:
                logger.error(f"Recovery move error: {e}")
        
        self.in_recovery_mode = False
        
        if recovery_success:
            self.ball_lost_count = 0
            logger.info("Ball recovery successful")
        else:
            logger.warning("Ball recovery failed")
        
        return recovery_success
    
    def get_best_ball_position(self):
        """获取置信度最高的ball_free小球位置"""
        try:
            # 从YOLO检测结果中获取ball_free的位置
            if hasattr(self.main_window, 'detection_overlay') and self.main_window.detection_overlay:
                boxes, scores, class_ids, tracks = self.main_window.detection_overlay
                
                # 寻找所有ball_free (class_id = 1)
                ball_free_candidates = []
                for box, score, class_id in zip(boxes, scores, class_ids):
                    if int(class_id) == self.ball_free_class_id and float(score) > self.min_confidence_threshold:
                        x1, y1, x2, y2 = box
                        ball_center_x = float((x1 + x2) / 2)
                        ball_center_y = float((y1 + y2) / 2)
                        
                        ball_info = {
                            'position': np.array([ball_center_x, ball_center_y], dtype=np.float32),
                            'confidence': float(score),
                            'box': [float(x1), float(y1), float(x2), float(y2)],
                            'distance_to_center': np.sqrt((ball_center_x - self.center_x)**2 + 
                                                        (ball_center_y - self.center_y)**2)
                        }
                        ball_free_candidates.append(ball_info)
                
                if ball_free_candidates:
                    # 选择置信度最高的小球作为目标
                    best_ball = max(ball_free_candidates, key=lambda x: x['confidence'])
                    
                    # 如果已有目标，检查是否需要切换目标
                    if self.target_ball_info is not None:
                        # 如果当前目标置信度低于新目标很多，或者当前目标消失，则切换
                        current_target_found = False
                        for candidate in ball_free_candidates:
                            pos_diff = np.linalg.norm(candidate['position'] - self.target_ball_info['position'])
                            if pos_diff < 50:  # 50像素范围内认为是同一个球
                                current_target_found = True
                                self.target_ball_info = candidate  # 更新目标信息
                                break
                        
                        if not current_target_found or best_ball['confidence'] > self.target_ball_info['confidence'] + 0.2:
                            self.target_ball_info = best_ball
                            # 只在非测试模式下记录切换日志
                            if not self.in_test_mode:
                                logger.info(f"Switched to new target with confidence {best_ball['confidence']:.3f}")
                    else:
                        self.target_ball_info = best_ball
                        # 只在非测试模式下记录初始选择日志
                        if not self.in_test_mode:
                            logger.info(f"Selected initial target with confidence {best_ball['confidence']:.3f}")
                    
                    # 重置球丢失计数
                    self.ball_lost_count = 0
                    return self.target_ball_info
        except Exception as e:
            logger.error(f"Error in get_best_ball_position: {e}")
        
        # 如果没有找到球，增加丢失计数
        self.ball_lost_count += 1
        return None

    def get_ball_position(self):
        """获取当前目标ball_free小球位置（保持兼容性）"""
        ball_info = self.get_best_ball_position()
        if ball_info:
            return ball_info['position']
        return None
    
    def calculate_boundary_distances(self):
        """计算到边界的距离"""
        if self.stage_center_pos is None:
            return 1.0, 1.0
        
        # 获取当前stage位置
        current_stage_pos = self.stage_center_pos
        if self.stage_thread.stage:
            try:
                current_stage_pos = self.stage_thread.stage.get_xy_position()
            except Exception as e:
                logger.warning(f"Could not get current stage position: {e}")
        
        dx_to_boundary = self.safe_range_microns - abs(current_stage_pos[0] - self.stage_center_pos[0])
        dy_to_boundary = self.safe_range_microns - abs(current_stage_pos[1] - self.stage_center_pos[1])
        
        # 标准化到[0,1]范围
        dx_normalized = max(0, dx_to_boundary) / self.safe_range_microns
        dy_normalized = max(0, dy_to_boundary) / self.safe_range_microns
        
        return dx_normalized, dy_normalized
    
    def get_state(self):
        """获取当前状态 - 增强版包含边界信息"""
        ball_info = self.get_best_ball_position()
        
        if ball_info is None:
            # 如果检测不到小球，返回上一次的状态或零状态
            if len(self.current_state) == self.state_dim:
                return self.current_state
            else:
                return np.zeros(self.state_dim, dtype=np.float32)
        
        ball_pos = ball_info['position']
        confidence = ball_info['confidence']
        
        # 计算相对中心的偏差（这是我们的任务目标）
        dx = float(ball_pos[0] - self.center_x)
        dy = float(ball_pos[1] - self.center_y)
        distance_to_center = float(np.sqrt(dx**2 + dy**2))
        
        # 计算速度
        if self.prev_ball_pos is not None:
            self.ball_velocity = ball_pos - self.prev_ball_pos
        
        # 获取当前stage位置
        current_stage_pos = self.stage_center_pos
        if self.stage_thread.stage:
            try:
                current_stage_pos = self.stage_thread.stage.get_xy_position()
            except Exception as e:
                logger.warning(f"Could not get current stage position: {e}")
        
        # 计算到边界的距离
        dx_to_boundary, dy_to_boundary = self.calculate_boundary_distances()
        
        # 构建状态向量（增加边界信息）
        state = np.array([
            dx / self.image_width,  # 标准化的x偏差
            dy / self.image_height,  # 标准化的y偏差
            float(self.ball_velocity[0]) / 10.0,  # 标准化的x速度
            float(self.ball_velocity[1]) / 10.0,  # 标准化的y速度
            float(self.current_state[0]) if len(self.current_state) > 0 else 0.0,  # 前一步的x偏差
            float(self.current_state[1]) if len(self.current_state) > 1 else 0.0,  # 前一步的y偏差
            float(current_stage_pos[0] - self.stage_center_pos[0]) / self.safe_range_microns,  # 标准化的stage x位置
            float(current_stage_pos[1] - self.stage_center_pos[1]) / self.safe_range_microns,  # 标准化的stage y位置
            confidence,  # 目标置信度
            distance_to_center / max(self.image_width, self.image_height),  # 标准化的距离
            dx_to_boundary,  # 到x边界的距离
            dy_to_boundary   # 到y边界的距离
        ], dtype=np.float32)
        
        if ball_pos is not None:
            self.prev_ball_pos = ball_pos.copy()
        self.current_state = state
        
        return state
    
    def calculate_boundary_penalty(self, action):
        """计算边界惩罚"""
        if self.stage_center_pos is None:
            return 0.0
        
        # 获取当前stage位置
        current_stage_pos = self.stage_center_pos
        if self.stage_thread.stage:
            try:
                current_stage_pos = self.stage_thread.stage.get_xy_position()
            except Exception as e:
                current_stage_pos = self.stage_center_pos
        
        # 预测新位置
        new_x = current_stage_pos[0] + action[0]
        new_y = current_stage_pos[1] + action[1]
        
        # 计算到边界的距离
        dx_to_boundary = self.safe_range_microns - abs(new_x - self.stage_center_pos[0])
        dy_to_boundary = self.safe_range_microns - abs(new_y - self.stage_center_pos[1])
        
        # 边界惩罚（越接近边界惩罚越大）
        boundary_penalty = 0.0
        warning_zone = 150.0  # 距离边界150μm时开始警告
        
        if dx_to_boundary < warning_zone:
            boundary_penalty -= (warning_zone - dx_to_boundary) * 0.02
        if dy_to_boundary < warning_zone:
            boundary_penalty -= (warning_zone - dy_to_boundary) * 0.02
        
        # 如果即将越界，给予严重惩罚
        if dx_to_boundary < 50 or dy_to_boundary < 50:
            boundary_penalty -= 5.0
        
        return boundary_penalty
    
    def calculate_reward(self, state, action, ball_info):
        """计算奖励 - 增强版包含自适应奖励和边界处理"""
        if ball_info is None:
            # 如果球丢失，给予惩罚，但尝试恢复
            if self.ball_lost_count >= self.max_ball_lost_steps:
                # 触发自动恢复
                recovery_success = self._auto_recover_ball()
                if recovery_success:
                    return -1.0, False, {'reason': 'ball_recovered'}
                else:
                    return -10.0, True, {'reason': 'ball_lost_permanent'}
            else:
                return -2.0, False, {'reason': 'ball_lost_temporary'}
        
        ball_pos = ball_info['position']
        confidence = ball_info['confidence']
        
        # 计算到图片中心的距离（这是核心任务目标）
        dx = float(ball_pos[0] - self.center_x)
        dy = float(ball_pos[1] - self.center_y)
        distance_to_center = float(np.sqrt(dx**2 + dy**2))
        max_distance = float(np.sqrt(self.center_x**2 + self.center_y**2))
        
        # 更新自适应奖励系统
        self.adaptive_reward.update_distance_history(distance_to_center)
        adaptive_bonus = self.adaptive_reward.calculate_adaptive_bonus(distance_to_center)
        
        # 1. 距离奖励（最重要）- 距离图片中心越近奖励越高
        distance_reward = 2.0 * (1.0 - (distance_to_center / max_distance))
        
        # 2. 稳定性奖励 - 鼓励平滑移动
        velocity_magnitude = float(np.linalg.norm(self.ball_velocity))
        stability_reward = 0.5 * float(np.exp(-velocity_magnitude / 5.0))
        
        # 3. 中心区域奖励 - 在图片中心区域给予额外奖励
        center_threshold = 30  # 像素
        in_center = bool(distance_to_center < center_threshold)
        center_reward = 10.0 if in_center else 0.0
        
        # 4. 置信度奖励 - 鼓励跟踪高置信度目标
        confidence_reward = 0.5 * confidence
        
        # 5. 动作惩罚 - 避免过大的移动
        action_penalty = -0.1 * float(np.linalg.norm(action)) / self.max_stage_step
        
        # 6. 时间惩罚 - 鼓励快速完成任务
        time_penalty = -0.01
        
        # 7. 渐进奖励 - 根据距离给予不同级别的奖励
        if distance_to_center < 50:
            proximity_reward = 5.0
        elif distance_to_center < 100:
            proximity_reward = 2.0
        elif distance_to_center < 200:
            proximity_reward = 1.0
        else:
            proximity_reward = 0.0
        
        # 8. 恢复奖励 - 如果刚从恢复模式回来，给予小额奖励
        recovery_reward = 1.0 if self.current_trajectory.get('recovery_triggered', False) and ball_info else 0.0
        
        # 9. 边界惩罚 - 新增
        boundary_penalty = self.calculate_boundary_penalty(action)
        
        # 10. 自适应奖励加成 - 新增
        adaptive_reward_bonus = adaptive_bonus
        
        # 总奖励
        total_reward = (
            distance_reward +
            stability_reward +
            center_reward +
            confidence_reward +
            proximity_reward +
            recovery_reward +
            action_penalty +
            time_penalty +
            boundary_penalty +
            adaptive_reward_bonus
        )
        
        # 检查是否成功（小球在图片中心区域稳定）
        if in_center and velocity_magnitude < 2.0:
            self.stable_count += 1
        else:
            self.stable_count = 0
        
        success = bool(self.stable_count >= 10)  # 连续10步稳定在中心
        if success:
            total_reward += 50.0  # 大的成功奖励
        
        return float(total_reward), success, {
            'distance_to_center': distance_to_center,
            'velocity': velocity_magnitude,
            'in_center': in_center,
            'stable_count': int(self.stable_count),
            'confidence': confidence,
            'target_position': ball_pos.tolist(),
            'ball_lost_count': int(self.ball_lost_count),
            'boundary_penalty': boundary_penalty,
            'adaptive_bonus': adaptive_bonus,
            'training_phase': self.training_phase
        }
    
    def check_safety(self, action):
        """检查动作安全性 - 优化版，立即检测安全边界违反"""
        if self.stage_center_pos is None:
            return True
        
        # 在恢复模式下放宽安全限制
        if self.in_recovery_mode:
            return True
        
        # 获取当前stage位置
        current_stage_pos = self.stage_center_pos
        if self.stage_thread.stage:
            try:
                current_stage_pos = self.stage_thread.stage.get_xy_position()
            except Exception as e:
                current_stage_pos = self.stage_center_pos
        
        # 预测新的stage位置
        new_x = float(current_stage_pos[0]) + float(action[0])
        new_y = float(current_stage_pos[1]) + float(action[1])
        
        # 检查是否在安全范围内
        dx_from_center = abs(new_x - float(self.stage_center_pos[0]))
        dy_from_center = abs(new_y - float(self.stage_center_pos[1]))
        
        if dx_from_center > self.safe_range_microns or dy_from_center > self.safe_range_microns:
            # 如果即将越界，记录违反信息
            logger.warning(f"Safety violation detected! Predicted position: ({new_x:.1f}, {new_y:.1f})")
            logger.warning(f"Distance from center: ({dx_from_center:.1f}, {dy_from_center:.1f}), Limit: {self.safe_range_microns}")
            return False
        
        return True
    
    def handle_safety_violation(self):
        """处理安全边界违规 - 优化版，立即重置episode"""
        logger.warning("Safety violation detected! Immediately terminating episode...")
        
        # 移动到安全位置（中心位置）
        self._move_to_center_position()
        
        # 等待移动完成并重新搜索球
        time.sleep(1.0)
        self._ensure_ball_in_view()
        
        return True
    
    def step(self, action):
        """执行一步动作 - 优化版，立即处理安全违反"""
        self.step_count += 1
        
        # 确保action是numpy数组
        if hasattr(action, 'cpu'):
            action = action.cpu().numpy()
        action = np.array(action, dtype=np.float32)
        
        # 限制动作范围
        action = np.clip(action, -self.max_action, self.max_action)
        
        # 安全检查 - 如果不安全，立即终止episode
        if not self.check_safety(action):
            # 立即终止episode并处理安全违反
            self.handle_safety_violation()
            reward = -10.0  # 严重惩罚
            done = True
            info = {'reason': 'safety_violation_immediate_termination'}
            
            # 记录步骤
            self.record_step(action, reward, done, info)
            return self.get_state(), reward, done, info
        
        # 执行stage移动 - 使用XY相对移动
        try:
            # 检查stage_thread是否有相对移动方法
            if hasattr(self.stage_thread, 'request_move_xy_relative'):
                self.stage_thread.request_move_xy_relative(float(action[0]), float(action[1]))
            else:
                # 备用方案：使用现有的移动方法
                logger.warning("request_move_xy_relative not found, using alternative method")
                # 这里可以添加其他移动方法
        except Exception as e:
            logger.error(f"Stage movement error: {e}")
        
        # 等待移动完成
        time.sleep(0.15)
        
        # 获取新状态
        next_state = self.get_state()
        ball_info = self.get_best_ball_position()
        
        # 计算奖励
        reward, success, info = self.calculate_reward(next_state, action, ball_info)
        
        self.episode_reward += reward
        
        # 检查终止条件
        done = False
        if success:
            done = True
            info['reason'] = 'success'
        elif self.step_count >= self.max_steps:
            done = True
            info['reason'] = 'max_steps'
        elif info.get('reason') == 'ball_lost_permanent':
            done = True
        
        # 记录步骤
        self.record_step(action, reward, done, info)
        
        if done:
            self.finish_episode(success)
        
        return next_state, float(reward), done, info
    
    def record_step(self, action, reward, done, info):
        """记录步骤数据"""
        try:
            ball_info = self.get_best_ball_position()
            
            # 获取当前stage位置
            current_stage_pos = self.stage_center_pos
            if self.stage_thread.stage:
                try:
                    current_stage_pos = self.stage_thread.stage.get_xy_position()
                except Exception as e:
                    current_stage_pos = self.stage_center_pos
            
            # 确保所有数据都是JSON可序列化的
            step_data = {
                'step': int(self.step_count),
                'timestamp': datetime.now().isoformat(),
                'state': self._convert_to_serializable(self.current_state),
                'action': self._convert_to_serializable(action),
                'reward': float(reward),
                'ball_info': {
                    'position': self._convert_to_serializable(ball_info['position']) if ball_info else None,
                    'confidence': float(ball_info['confidence']) if ball_info else 0.0,
                    'distance_to_center': float(ball_info['distance_to_center']) if ball_info else 0.0
                } if ball_info else None,
                'stage_position': self._convert_to_serializable(list(current_stage_pos)),
                'done': bool(done),
                'info': self._convert_to_serializable(info),
                'ball_lost_count': int(self.ball_lost_count),
                'in_recovery_mode': bool(self.in_recovery_mode),
                'training_phase': self.training_phase
            }
            
            self.current_trajectory['steps'].append(step_data)
            
        except Exception as e:
            logger.error(f"Error recording step: {e}")
    
    def finish_episode(self, success):
        """完成一个episode"""
        try:
            self.current_trajectory['end_time'] = datetime.now().isoformat()
            self.current_trajectory['total_reward'] = float(self.episode_reward)
            self.current_trajectory['success'] = bool(success)
            self.current_trajectory['total_steps'] = int(self.step_count)
            self.current_trajectory['max_ball_lost_count'] = int(max([step.get('ball_lost_count', 0) for step in self.current_trajectory['steps']], default=0))
            
            # 确保轨迹数据是可序列化的
            trajectory_copy = self._convert_to_serializable(self.current_trajectory.copy())
            
            # 添加到轨迹列表
            self.episode_trajectories.append(trajectory_copy)
            
            # 发送信号
            self.episode_finished.emit(len(self.episode_trajectories), float(self.episode_reward), bool(success))
            
        except Exception as e:
            logger.error(f"Error finishing episode: {e}")
    
    def save_trajectories(self, filename):
        """保存轨迹数据"""
        try:
            trajectory_data = {
                'metadata': {
                    'creation_time': datetime.now().isoformat(),
                    'total_episodes': len(self.episode_trajectories),
                    'environment_config': {
                        'image_width': int(self.image_width),
                        'image_height': int(self.image_height),
                        'center_x': int(self.center_x),
                        'center_y': int(self.center_y),
                        'max_stage_step': float(self.max_stage_step),
                        'safe_range_microns': float(self.safe_range_microns),
                        'safety_margin': float(self.safety_margin),
                        'state_dim': int(self.state_dim),
                        'action_dim': int(self.action_dim),
                        'ball_free_class_id': int(self.ball_free_class_id),
                        'min_confidence_threshold': float(self.min_confidence_threshold),
                        'auto_recovery_enabled': bool(self.auto_recovery_enabled),
                        'max_ball_lost_steps': int(self.max_ball_lost_steps),
                        'phase_transition_episodes': self.phase_transition_episodes,
                        'stage_center_pos': self._convert_to_serializable(self.stage_center_pos),
                        'image_to_stage_scale': self._convert_to_serializable(self.image_to_stage_scale)
                    }
                },
                'episodes': self._convert_to_serializable(self.episode_trajectories)
            }
            
            # 确保目录存在
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            
            with open(filename, 'w') as f:
                json.dump(trajectory_data, f, indent=2, ensure_ascii=False)
            
            print(f"Trajectories saved to {filename}")
            
        except Exception as e:
            logger.error(f"Error saving trajectories: {e}")
    
    def load_trajectories(self, filename):
        """加载轨迹数据"""
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
            
            self.episode_trajectories = data.get('episodes', [])
            print(f"Loaded {len(self.episode_trajectories)} episodes from {filename}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load trajectories: {e}")
            return False
    
    # 新增方法：设置自动恢复参数
    def set_auto_recovery_params(self, enabled=True, max_lost_steps=10):
        """设置自动恢复参数"""
        self.auto_recovery_enabled = enabled
        self.max_ball_lost_steps = max_lost_steps
        logger.info(f"Auto recovery: {'enabled' if enabled else 'disabled'}, max lost steps: {max_lost_steps}")