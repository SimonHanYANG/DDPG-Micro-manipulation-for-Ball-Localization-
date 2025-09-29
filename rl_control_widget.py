# rl_control_widget.py - 添加测试功能的完整版本

import os
import json
from datetime import datetime
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, 
                            QLabel, QSpinBox, QGroupBox, QFormLayout, QTextEdit,
                            QProgressBar, QTabWidget, QTableWidget, QTableWidgetItem,
                            QHeaderView, QFileDialog, QCheckBox, QDoubleSpinBox,
                            QScrollArea, QFrame)
from PyQt6.QtCore import Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QFont, QColor
import pyqtgraph as pg
import numpy as np

from rl_trainer import RLTrainer

class RLControlWidget(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.trainer = None
        self.training_completed = False
        self.test_results = None
        
        # 添加进度跟踪变量
        self.training_start_episode = 0  # 训练开始时的episode数
        self.training_target_episodes = 0  # 训练目标episode数
        
        self.setup_ui()
        self.setup_trainer()
        
        # 更新定时器
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_display)
        self.update_timer.start(1000)  # 每秒更新一次
        
    def setup_ui(self):
        """设置界面"""
        layout = QVBoxLayout(self)
        
        # 标题
        title = QLabel("Reinforcement Learning Control & Testing")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        
        # 标签页
        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget)
        
        # 训练控制标签页
        self.setup_training_tab()
        
        # 测试标签页
        self.setup_testing_tab()
        
        # 监控标签页
        self.setup_monitoring_tab()
        
        # 数据管理标签页
        self.setup_data_tab()
        
    def setup_training_tab(self):
        """设置训练控制标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 训练参数组
        params_group = QGroupBox("Training Parameters")
        params_layout = QFormLayout(params_group)
        
        self.max_episodes_spin = QSpinBox()
        self.max_episodes_spin.setRange(1, 100000)
        self.max_episodes_spin.setValue(1000)
        self.max_episodes_spin.setToolTip("Total episodes to train (will continue from current episode)")
        params_layout.addRow("Max Episodes:", self.max_episodes_spin)
        
        # 添加当前episode显示
        self.current_total_episodes_label = QLabel("0")
        params_layout.addRow("Current Total Episodes:", self.current_total_episodes_label)
        
        # 添加额外episode训练选项
        self.additional_episodes_spin = QSpinBox()
        self.additional_episodes_spin.setRange(1, 10000)
        self.additional_episodes_spin.setValue(100)
        self.additional_episodes_spin.setToolTip("Additional episodes to train from current point")
        params_layout.addRow("Additional Episodes:", self.additional_episodes_spin)
        
        self.save_interval_spin = QSpinBox()
        self.save_interval_spin.setRange(1, 100)
        self.save_interval_spin.setValue(10)
        params_layout.addRow("Save Interval:", self.save_interval_spin)
        
        # 添加显示中心标识的复选框
        self.show_center_checkbox = QCheckBox("Show Target Center")
        self.show_center_checkbox.setChecked(True)
        self.show_center_checkbox.stateChanged.connect(self.toggle_center_display)
        params_layout.addRow("", self.show_center_checkbox)
        
        # 添加连续训练选项
        self.continuous_training_checkbox = QCheckBox("Continuous Training")
        self.continuous_training_checkbox.setChecked(False)
        self.continuous_training_checkbox.setToolTip("Automatically continue training when max episodes reached")
        params_layout.addRow("", self.continuous_training_checkbox)
        
        layout.addWidget(params_group)
        
        # 添加自动管理选项
        auto_group = QGroupBox("Automatic Management")
        auto_layout = QFormLayout(auto_group)
        
        self.auto_recovery_checkbox = QCheckBox("Auto Ball Recovery")
        self.auto_recovery_checkbox.setChecked(True)
        self.auto_recovery_checkbox.setToolTip("Automatically search for lost balls")
        auto_layout.addRow("", self.auto_recovery_checkbox)
        
        self.auto_episode_checkbox = QCheckBox("Auto Episode Reset")
        self.auto_episode_checkbox.setChecked(True)
        self.auto_episode_checkbox.setToolTip("Automatically retry failed episodes")
        auto_layout.addRow("", self.auto_episode_checkbox)
        
        self.max_lost_steps_spin = QSpinBox()
        self.max_lost_steps_spin.setRange(5, 50)
        self.max_lost_steps_spin.setValue(10)
        self.max_lost_steps_spin.setToolTip("Max steps before triggering ball recovery")
        auto_layout.addRow("Max Lost Steps:", self.max_lost_steps_spin)
        
        self.max_reset_attempts_spin = QSpinBox()
        self.max_reset_attempts_spin.setRange(1, 10)
        self.max_reset_attempts_spin.setValue(3)
        self.max_reset_attempts_spin.setToolTip("Max attempts to reset failed episodes")
        auto_layout.addRow("Max Reset Attempts:", self.max_reset_attempts_spin)
        
        layout.addWidget(auto_group)
        
        # 控制按钮
        control_layout = QHBoxLayout()
        
        self.start_btn = QPushButton("Start Training")
        self.start_btn.setStyleSheet("background-color: #99FF99; font-weight: bold;")
        self.start_btn.clicked.connect(self.start_training)
        control_layout.addWidget(self.start_btn)
        
        # 添加继续训练按钮
        self.continue_btn = QPushButton("Continue Training")
        self.continue_btn.setStyleSheet("background-color: #99CCFF; font-weight: bold;")
        self.continue_btn.clicked.connect(self.continue_training)
        self.continue_btn.setEnabled(False)
        control_layout.addWidget(self.continue_btn)
        
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setStyleSheet("background-color: #FFFF99; font-weight: bold;")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.pause_training)
        control_layout.addWidget(self.pause_btn)
        
        self.resume_btn = QPushButton("Resume")
        self.resume_btn.setStyleSheet("background-color: #99CCFF; font-weight: bold;")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self.resume_training)
        control_layout.addWidget(self.resume_btn)
        
        self.stop_btn = QPushButton("Stop Training")
        self.stop_btn.setStyleSheet("background-color: #FF9999; font-weight: bold;")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        control_layout.addWidget(self.stop_btn)
        
        layout.addLayout(control_layout)
        
        # 状态显示
        status_group = QGroupBox("Training Status")
        status_layout = QVBoxLayout(status_group)
        
        self.status_label = QLabel("Ready to start training")
        self.status_label.setStyleSheet("background-color: #F0F0F0; padding: 5px;")
        status_layout.addWidget(self.status_label)
        
        self.progress_bar = QProgressBar()
        status_layout.addWidget(self.progress_bar)
        
        # 当前训练信息
        info_layout = QFormLayout()
        
        self.current_episode_label = QLabel("0")
        info_layout.addRow("Current Episode:", self.current_episode_label)
        
        self.episode_reward_label = QLabel("0.0")
        info_layout.addRow("Last Episode Reward:", self.episode_reward_label)
        
        self.success_rate_label = QLabel("0.0%")
        info_layout.addRow("Success Rate (last 50):", self.success_rate_label)
        
        self.buffer_size_label = QLabel("0")
        info_layout.addRow("Replay Buffer Size:", self.buffer_size_label)
        
        # 添加训练时间显示
        self.training_time_label = QLabel("00:00:00")
        info_layout.addRow("Training Time:", self.training_time_label)
        
        status_layout.addLayout(info_layout)
        layout.addWidget(status_group)
        
        self.tab_widget.addTab(tab, "Training Control")
    
    def setup_testing_tab(self):
        """设置模型测试标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 测试参数组
        test_params_group = QGroupBox("Test Parameters")
        test_params_layout = QFormLayout(test_params_group)
        
        self.test_episodes_spin = QSpinBox()
        self.test_episodes_spin.setRange(1, 100)
        self.test_episodes_spin.setValue(10)
        self.test_episodes_spin.setToolTip("Number of test episodes to run")
        test_params_layout.addRow("Test Episodes:", self.test_episodes_spin)
        
        # 添加测试模式选择
        self.test_mode_checkbox = QCheckBox("Detailed Analysis")
        self.test_mode_checkbox.setChecked(True)
        self.test_mode_checkbox.setToolTip("Record detailed trajectory and analysis data")
        test_params_layout.addRow("", self.test_mode_checkbox)
        
        layout.addWidget(test_params_group)
        
        # 测试控制按钮
        test_control_layout = QHBoxLayout()
        
        self.start_test_btn = QPushButton("Start Model Test")
        self.start_test_btn.setStyleSheet("background-color: #FFCC99; font-weight: bold; font-size: 14px;")
        self.start_test_btn.clicked.connect(self.start_testing)
        test_control_layout.addWidget(self.start_test_btn)
        
        self.stop_test_btn = QPushButton("Stop Test")
        self.stop_test_btn.setStyleSheet("background-color: #FF9999; font-weight: bold;")
        self.stop_test_btn.setEnabled(False)
        self.stop_test_btn.clicked.connect(self.stop_testing)
        test_control_layout.addWidget(self.stop_test_btn)
        
        layout.addLayout(test_control_layout)
        
        # 测试状态显示
        test_status_group = QGroupBox("Test Status")
        test_status_layout = QVBoxLayout(test_status_group)
        
        self.test_status_label = QLabel("Ready to test model")
        self.test_status_label.setStyleSheet("background-color: #F0F0F0; padding: 5px;")
        test_status_layout.addWidget(self.test_status_label)
        
        self.test_progress_bar = QProgressBar()
        test_status_layout.addWidget(self.test_progress_bar)
        
        # 测试进度信息
        test_info_layout = QFormLayout()
        
        self.current_test_label = QLabel("0")
        test_info_layout.addRow("Current Test:", self.current_test_label)
        
        self.test_success_rate_label = QLabel("0.0%")
        test_info_layout.addRow("Success Rate:", self.test_success_rate_label)
        
        self.avg_improvement_label = QLabel("0.0%")
        test_info_layout.addRow("Avg Improvement:", self.avg_improvement_label)
        
        test_status_layout.addLayout(test_info_layout)
        layout.addWidget(test_status_group)
        
        # 测试结果显示区域
        results_group = QGroupBox("Test Results Summary")
        results_layout = QVBoxLayout(results_group)
        
        # 创建滚动区域
        scroll_area = QScrollArea()
        scroll_widget = QWidget()
        self.results_layout = QVBoxLayout(scroll_widget)
        
        self.results_summary_label = QLabel("No test results yet. Run a test to see results here.")
        self.results_summary_label.setWordWrap(True)
        self.results_summary_label.setStyleSheet("background-color: #F8F8F8; padding: 10px; border: 1px solid #DDD;")
        self.results_layout.addWidget(self.results_summary_label)
        
        scroll_area.setWidget(scroll_widget)
        scroll_area.setWidgetResizable(True)
        results_layout.addWidget(scroll_area)
        
        layout.addWidget(results_group)
        
        self.tab_widget.addTab(tab, "Model Testing")
    
    def setup_monitoring_tab(self):
        """设置监控标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 性能图表
        charts_layout = QVBoxLayout()
        
        # 奖励图表
        self.reward_plot = pg.PlotWidget(title="Episode Rewards")
        self.reward_plot.setLabel('left', 'Reward')
        self.reward_plot.setLabel('bottom', 'Episode')
        self.reward_curve = self.reward_plot.plot(pen='b')
        charts_layout.addWidget(self.reward_plot)
        
        # 成功率图表
        self.success_plot = pg.PlotWidget(title="Success Rate")
        self.success_plot.setLabel('left', 'Success Rate')
        self.success_plot.setLabel('bottom', 'Episode')
        self.success_curve = self.success_plot.plot(pen='g')
        charts_layout.addWidget(self.success_plot)
        
        layout.addLayout(charts_layout)
        
        self.tab_widget.addTab(tab, "Monitoring")
    
    def setup_data_tab(self):
        """设置数据管理标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # 数据文件管理
        file_group = QGroupBox("Data Management")
        file_layout = QVBoxLayout(file_group)
        
        # 保存/加载按钮
        file_btn_layout = QHBoxLayout()
        
        save_checkpoint_btn = QPushButton("Save Checkpoint")
        save_checkpoint_btn.clicked.connect(self.save_checkpoint)
        file_btn_layout.addWidget(save_checkpoint_btn)
        
        load_checkpoint_btn = QPushButton("Load Checkpoint")
        load_checkpoint_btn.clicked.connect(self.load_checkpoint)
        file_btn_layout.addWidget(load_checkpoint_btn)
        
        save_trajectories_btn = QPushButton("Save Trajectories")
        save_trajectories_btn.clicked.connect(self.save_trajectories)
        file_btn_layout.addWidget(save_trajectories_btn)
        
        load_trajectories_btn = QPushButton("Load Trajectories")
        load_trajectories_btn.clicked.connect(self.load_trajectories)
        file_btn_layout.addWidget(load_trajectories_btn)
        
        file_layout.addLayout(file_btn_layout)
        
        # 测试结果管理
        test_file_btn_layout = QHBoxLayout()
        
        save_test_results_btn = QPushButton("Save Test Results")
        save_test_results_btn.clicked.connect(self.save_test_results)
        test_file_btn_layout.addWidget(save_test_results_btn)
        
        load_test_results_btn = QPushButton("Load Test Results")
        load_test_results_btn.clicked.connect(self.load_test_results)
        test_file_btn_layout.addWidget(load_test_results_btn)
        
        file_layout.addLayout(test_file_btn_layout)
        
        # 轨迹表格
        self.trajectory_table = QTableWidget()
        self.trajectory_table.setColumnCount(7)
        self.trajectory_table.setHorizontalHeaderLabels([
            "Episode", "Start Time", "Steps", "Reward", "Success", "Recovery", "Reason"
        ])
        self.trajectory_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        file_layout.addWidget(self.trajectory_table)
        
        layout.addWidget(file_group)
        
        self.tab_widget.addTab(tab, "Data Management")
    
    def setup_trainer(self):
        """设置训练器"""
        self.trainer = RLTrainer(self.main_window)
        
        # 连接信号
        self.trainer.training_status.connect(self.update_status)
        self.trainer.episode_completed.connect(self.on_episode_completed)
        self.trainer.training_metrics.connect(self.update_metrics)
        self.trainer.finished.connect(self.on_training_finished)
        self.trainer.test_completed.connect(self.on_test_completed)
        self.trainer.test_step_update.connect(self.on_test_step_update)
        
        # 连接环境信号以显示中心标识
        if hasattr(self.trainer, 'env'):
            self.trainer.env.target_center_signal.connect(self.show_center_marker_signal)
        
        # 训练时间跟踪
        self.training_start_time = None
        self.training_timer = QTimer()
        self.training_timer.timeout.connect(self.update_training_time)
    
    def show_center_marker_signal(self, center_x, center_y):
        """显示图片中心标识"""
        self.main_window.center_marker = (center_x, center_y)
        self.main_window.show_center_marker = True
    
    def toggle_center_display(self, state):
        """切换中心标识显示"""
        if self.trainer and hasattr(self.trainer, 'env'):
            if state == 2:  # Checked
                self.trainer.env.target_center_signal.emit(
                    self.trainer.env.center_x, 
                    self.trainer.env.center_y
                )
                self.main_window.show_center_marker = True
            else:
                self.main_window.show_center_marker = False
    
    @pyqtSlot(str, str)
    def update_status(self, message, msg_type):
        """更新状态显示"""
        # 更新训练状态
        self.status_label.setText(message)
        
        # 如果是测试相关消息，也更新测试状态
        if "test" in message.lower() or "testing" in message.lower():
            self.test_status_label.setText(message)
        
        if msg_type == "error":
            style = "background-color: #FFCCCC; color: #CC0000; padding: 5px;"
        elif msg_type == "warning":
            style = "background-color: #FFFFCC; color: #CC6600; padding: 5px;"
        else:  # info
            style = "background-color: #CCFFCC; color: #006600; padding: 5px;"
        
        self.status_label.setStyleSheet(style)
        if "test" in message.lower() or "testing" in message.lower():
            self.test_status_label.setStyleSheet(style)
    
    @pyqtSlot(int, float, bool, dict)
    def on_episode_completed(self, episode, reward, success, metrics):
        """处理episode完成"""
        self.current_episode_label.setText(str(episode))
        self.episode_reward_label.setText(f"{reward:.2f}")
        self.success_rate_label.setText(f"{metrics.get('success_rate', 0)*100:.1f}%")
        self.buffer_size_label.setText(str(metrics.get('replay_buffer_size', 0)))
        
        # 更新总episode数
        if hasattr(self.trainer, 'agent'):
            total_episodes = self.trainer.agent.training_episodes
            self.current_total_episodes_label.setText(str(total_episodes))
        
        # 修复进度条计算
        self.update_progress_bar(episode)
        
        # 更新轨迹表格
        self.update_trajectory_table()
    
    def update_progress_bar(self, current_episode):
        """更新进度条 - 修复计算逻辑"""
        try:
            if hasattr(self, 'trainer') and self.trainer:
                # 获取训练的总目标episode数
                target_episodes = self.training_target_episodes
                start_episode = self.training_start_episode
                
                if target_episodes > 0:
                    # 计算实际进度：(当前episode - 开始episode) / (目标episode - 开始episode)
                    episodes_completed = current_episode - start_episode
                    total_episodes_to_train = target_episodes - start_episode
                    
                    if total_episodes_to_train > 0:
                        progress_percentage = (episodes_completed / total_episodes_to_train) * 100
                        progress_percentage = min(100, max(0, progress_percentage))  # 限制在0-100之间
                        
                        self.progress_bar.setValue(int(progress_percentage))
                        
                        # 调试信息
                        print(f"Progress: {current_episode}/{target_episodes} episodes, "
                              f"{episodes_completed}/{total_episodes_to_train} to train, "
                              f"{progress_percentage:.1f}%")
                    else:
                        self.progress_bar.setValue(100)
                else:
                    # 如果没有设置目标，使用原有逻辑作为备用
                    if hasattr(self.trainer, 'max_episodes') and self.trainer.max_episodes > 0:
                        progress = (current_episode / self.trainer.max_episodes) * 100
                        self.progress_bar.setValue(int(min(100, progress)))
                    
        except Exception as e:
            print(f"Error updating progress bar: {e}")
    
    @pyqtSlot()
    def on_training_finished(self):
        """处理训练完成"""
        self.training_completed = True
        self.training_timer.stop()
        
        # 确保进度条达到100%
        self.progress_bar.setValue(100)
        
        # 更新按钮状态
        self.start_btn.setEnabled(True)
        self.continue_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        
        # 启用测试按钮
        self.start_test_btn.setEnabled(True)
        
        # 检查是否启用连续训练
        if self.continuous_training_checkbox.isChecked():
            self.update_status("Training completed (100%). Auto-continuing with additional episodes...", "info")
            QTimer.singleShot(1000, self.continue_training)
        else:
            self.update_status("Training completed successfully (100%). You can now test the model.", "info")
    

    @pyqtSlot(dict)
    def on_test_completed(self, test_summary):
        """处理测试完成"""
        self.test_results = test_summary
        
        # 确保测试进度条达到100%
        self.test_progress_bar.setValue(100)
        
        # 更新按钮状态
        self.start_test_btn.setEnabled(True)
        self.stop_test_btn.setEnabled(False)
        
        # 更新测试结果显示
        self.update_test_results_display(test_summary)
        
        # 切换到测试标签页显示结果
        self.tab_widget.setCurrentIndex(1)  # 测试标签页
        
        self.update_status("Model testing completed (100%). Check results in the testing tab.", "info")

    
    @pyqtSlot(int, dict)
    def on_test_step_update(self, current_test, test_result):
        """处理测试步骤更新"""
        self.current_test_label.setText(str(current_test))
        
        # 更新测试进度条 - 修复计算
        total_tests = self.test_episodes_spin.value()
        if total_tests > 0:
            progress = (current_test / total_tests) * 100
            progress = min(100, max(0, progress))
            self.test_progress_bar.setValue(int(progress))
        
        # 如果有结果，更新统计
        if test_result and hasattr(self.trainer, 'test_results'):
            # 计算到目前为止的成功率
            completed_tests = [r for r in self.trainer.test_results if r]
            if completed_tests:
                success_rate = sum(1 for r in completed_tests if r.get('success', False)) / len(completed_tests)
                self.test_success_rate_label.setText(f"{success_rate*100:.1f}%")
                
                # 计算平均改善率
                improvements = [r.get('improvement_percentage', 0) for r in completed_tests]
                avg_improvement = np.mean(improvements) if improvements else 0
                self.avg_improvement_label.setText(f"{avg_improvement:.1f}%")

    @pyqtSlot(dict)
    def update_metrics(self, metrics):
        """更新训练指标"""
        pass
    
    def update_test_results_display(self, test_summary):
        """更新测试结果显示"""
        if not test_summary:
            return
        
        # 清除旧的结果显示
        for i in reversed(range(self.results_layout.count())): 
            self.results_layout.itemAt(i).widget().setParent(None)
        
        # 创建结果摘要文本
        metadata = test_summary.get('test_metadata', {})
        success_metrics = test_summary.get('success_metrics', {})
        distance_metrics = test_summary.get('distance_metrics', {})
        performance_metrics = test_summary.get('performance_metrics', {})
        
        summary_text = f"""
<h3 style='color: #2E8B57;'>🎯 Model Test Results</h3>

<h4 style='color: #4169E1;'>📊 Overall Performance</h4>
<p><b>Total Tests:</b> {metadata.get('total_tests', 0)}</p>
<p><b>Model Episodes Trained:</b> {metadata.get('model_episodes_trained', 0)}</p>
<p><b>Success Rate:</b> <span style='color: {'#27AE60' if success_metrics.get('success_rate', 0) > 0.7 else '#E74C3C'};'>{success_metrics.get('success_rate', 0)*100:.1f}%</span> ({success_metrics.get('successful_tests', 0)}/{metadata.get('total_tests', 0)})</p>
<p><b>Near Center Rate:</b> <span style='color: {'#27AE60' if success_metrics.get('near_center_rate', 0) > 0.8 else '#E74C3C'};'>{success_metrics.get('near_center_rate', 0)*100:.1f}%</span> ({success_metrics.get('near_center_tests', 0)}/{metadata.get('total_tests', 0)})</p>

<h4 style='color: #4169E1;'>📏 Distance Performance</h4>
<p><b>Average Initial Distance:</b> {distance_metrics.get('avg_initial_distance', 0):.1f} pixels</p>
<p><b>Average Final Distance:</b> {distance_metrics.get('avg_final_distance', 0):.1f} pixels</p>
<p><b>Average Improvement:</b> <span style='color: {'#27AE60' if distance_metrics.get('avg_improvement_percentage', 0) > 0 else '#E74C3C'};'>{distance_metrics.get('avg_improvement_percentage', 0):+.1f}%</span> ({distance_metrics.get('avg_distance_improvement', 0):+.1f} pixels)</p>
<p><b>Best Improvement:</b> <span style='color: #27AE60;'>{distance_metrics.get('best_improvement', 0):.1f} pixels</span></p>

<h4 style='color: #4169E1;'>⚡ Efficiency Metrics</h4>
<p><b>Average Steps per Test:</b> {performance_metrics.get('avg_steps', 0):.1f}</p>
<p><b>Average Reward per Test:</b> {performance_metrics.get('avg_reward', 0):.2f}</p>
<p><b>Average Test Duration:</b> {performance_metrics.get('avg_duration', 0):.1f} seconds</p>
<p><b>Total Test Time:</b> {performance_metrics.get('total_duration', 0):.1f} seconds</p>
        """
        
        # 添加详细结果分析
        detailed_results = test_summary.get('detailed_results', [])
        if detailed_results:
            summary_text += f"""
<h4 style='color: #4169E1;'>📋 Individual Test Results</h4>
<table border='1' style='border-collapse: collapse; width: 100%;'>
<tr style='background-color: #F0F0F0;'>
    <th>Test</th><th>Success</th><th>Initial Dist.</th><th>Final Dist.</th><th>Improvement</th><th>Steps</th><th>Reason</th>
</tr>
"""
            
            for result in detailed_results:
                success_icon = "✅" if result.get('success', False) else "❌"
                near_center_icon = "🎯" if result.get('near_center', False) else ""
                improvement = result.get('improvement_percentage', 0)
                improvement_color = '#27AE60' if improvement > 0 else '#E74C3C'
                
                summary_text += f"""
<tr>
    <td>{result.get('test_episode', 0)}</td>
    <td>{success_icon} {near_center_icon}</td>
    <td>{result.get('initial_distance', 0):.1f}px</td>
    <td>{result.get('final_distance', 0):.1f}px</td>
    <td style='color: {improvement_color};'>{improvement:+.1f}%</td>
    <td>{result.get('steps_taken', 0)}</td>
    <td>{result.get('termination_reason', 'unknown')}</td>
</tr>
"""
            
            summary_text += "</table>"
        
        # 添加建议
        success_rate = success_metrics.get('success_rate', 0)
        avg_improvement = distance_metrics.get('avg_improvement_percentage', 0)
        
        summary_text += f"""
<h4 style='color: #4169E1;'>💡 Analysis & Recommendations</h4>
"""
        
        if success_rate > 0.8:
            summary_text += "<p style='color: #27AE60;'>🌟 <b>Excellent Performance!</b> Model successfully centers balls in most cases.</p>"
        elif success_rate > 0.5:
            summary_text += "<p style='color: #F39C12;'>⚠️ <b>Good Performance</b> but room for improvement. Consider additional training.</p>"
        else:
            summary_text += "<p style='color: #E74C3C;'>🔧 <b>Needs Improvement</b>. Model requires more training or parameter tuning.</p>"
        
        if avg_improvement > 50:
            summary_text += "<p style='color: #27AE60;'>📈 Model consistently improves ball positioning significantly.</p>"
        elif avg_improvement > 20:
            summary_text += "<p style='color: #F39C12;'>📊 Model shows moderate improvement in ball positioning.</p>"
        else:
            summary_text += "<p style='color: #E74C3C;'>📉 Model shows limited improvement. Consider retraining or adjusting rewards.</p>"
        
        # 创建结果标签
        results_label = QLabel(summary_text)
        results_label.setWordWrap(True)
        results_label.setStyleSheet("""
            background-color: white; 
            padding: 15px; 
            border: 2px solid #3498DB; 
            border-radius: 8px;
            font-family: Arial;
            font-size: 11px;
        """)
        
        self.results_layout.addWidget(results_label)
    
    def update_display(self):
        """更新显示内容"""
        if self.trainer and hasattr(self.trainer, 'episode_rewards'):
            # 更新奖励图表
            episodes = list(range(1, len(self.trainer.episode_rewards) + 1))
            self.reward_curve.setData(episodes, self.trainer.episode_rewards)
            
            # 更新成功率图表
            if self.trainer.success_rate:
                self.success_curve.setData(episodes, [sr * 100 for sr in self.trainer.success_rate])
    
    def update_training_time(self):
        """更新训练时间显示"""
        if self.training_start_time:
            from datetime import datetime, timedelta
            elapsed = datetime.now() - self.training_start_time
            hours, remainder = divmod(elapsed.total_seconds(), 3600)
            minutes, seconds = divmod(remainder, 60)
            time_str = f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}"
            self.training_time_label.setText(time_str)
    
    def update_trajectory_table(self):
        """更新轨迹表格"""
        if not self.trainer or not hasattr(self.trainer, 'env'):
            return
        
        trajectories = self.trainer.env.episode_trajectories
        self.trajectory_table.setRowCount(len(trajectories))
        
        for i, traj in enumerate(trajectories):
            self.trajectory_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.trajectory_table.setItem(i, 1, QTableWidgetItem(traj.get('start_time', 'N/A')))
            self.trajectory_table.setItem(i, 2, QTableWidgetItem(str(traj.get('total_steps', 0))))
            self.trajectory_table.setItem(i, 3, QTableWidgetItem(f"{traj.get('total_reward', 0):.2f}"))
            self.trajectory_table.setItem(i, 4, QTableWidgetItem("Yes" if traj.get('success', False) else "No"))
            self.trajectory_table.setItem(i, 5, QTableWidgetItem("Yes" if traj.get('recovery_triggered', False) else "No"))
            
            # 获取最后一步的原因
            reason = "Unknown"
            if traj.get('steps'):
                last_step = traj['steps'][-1]
                reason = last_step.get('info', {}).get('reason', 'Unknown')
            
            self.trajectory_table.setItem(i, 6, QTableWidgetItem(reason))
    
    def start_training(self):
        """开始训练"""
        if not self.main_window.yolo_detecting:
            self.update_status("Please start YOLO detection first", "warning")
            return
        
        max_episodes = self.max_episodes_spin.value()
        
        # 记录训练开始状态
        self.training_start_episode = 0
        if hasattr(self.trainer, 'agent') and hasattr(self.trainer.agent, 'training_episodes'):
            self.training_start_episode = self.trainer.agent.training_episodes
        
        self.training_target_episodes = max_episodes
        
        # 应用自动管理设置
        if hasattr(self.trainer, 'env'):
            self.trainer.env.set_auto_recovery_params(
                enabled=self.auto_recovery_checkbox.isChecked(),
                max_lost_steps=self.max_lost_steps_spin.value()
            )
        
        if hasattr(self.trainer, 'set_auto_episode_params'):
            self.trainer.set_auto_episode_params(
                enabled=self.auto_episode_checkbox.isChecked(),
                max_attempts=self.max_reset_attempts_spin.value()
            )
        
        # 开始训练
        self.trainer.start_training(max_episodes)
        self.training_completed = False
        
        # 开始训练时间跟踪
        from datetime import datetime
        self.training_start_time = datetime.now()
        self.training_timer.start(1000)
        
        # 更新按钮状态
        self.start_btn.setEnabled(False)
        self.continue_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.start_test_btn.setEnabled(False)
        
        # 重置进度条 - 设置正确的范围
        self.progress_bar.setValue(0)
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)  # 使用百分比而不是绝对数值
        
        # 显示训练信息
        self.update_status(f"Starting training from episode {self.training_start_episode + 1} to {max_episodes}", "info")
    
    
    def continue_training(self):
        """继续训练额外的episodes"""
        if not self.main_window.yolo_detecting:
            self.update_status("Please start YOLO detection first", "warning")
            return
        
        # 获取当前已训练的episode数
        current_episodes = 0
        if hasattr(self.trainer, 'agent'):
            current_episodes = self.trainer.agent.training_episodes
        
        # 计算新的最大episode数
        additional_episodes = self.additional_episodes_spin.value()
        new_max_episodes = current_episodes + additional_episodes
        
        # 更新最大episode数显示
        self.max_episodes_spin.setValue(new_max_episodes)
        
        # 更新训练进度跟踪
        self.training_start_episode = current_episodes
        self.training_target_episodes = new_max_episodes
        
        self.update_status(f"Continuing training from episode {current_episodes + 1} to {new_max_episodes}", "info")
        
        # 开始训练
        self.trainer.start_training(new_max_episodes)
        self.training_completed = False
        
        # 重新开始训练时间跟踪（如果之前停止了）
        if not self.training_timer.isActive():
            from datetime import datetime
            self.training_start_time = datetime.now()
            self.training_timer.start(1000)
        
        # 更新按钮状态
        self.start_btn.setEnabled(False)
        self.continue_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.start_test_btn.setEnabled(False)
        
        # 重置进度条
        self.progress_bar.setValue(0)
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)

    def start_testing(self):
        """开始模型测试"""
        if not self.main_window.yolo_detecting:
            self.update_status("Please start YOLO detection first", "warning")
            return
        
        if hasattr(self.trainer, 'agent') and self.trainer.agent.training_episodes == 0:
            self.update_status("No trained model found. Please train the model first or load a checkpoint.", "warning")
            return
        
        test_episodes = self.test_episodes_spin.value()
        
        self.update_status(f"Starting model test with {test_episodes} episodes...", "info")
        
        # 初始化测试状态
        self.trainer.test_results = []
        
        # 开始测试
        self.trainer.start_testing(test_episodes)
        
        # 更新按钮状态
        self.start_test_btn.setEnabled(False)
        self.stop_test_btn.setEnabled(True)
        
        # 重置测试进度
        self.test_progress_bar.setValue(0)
        self.test_progress_bar.setMinimum(0)
        self.test_progress_bar.setMaximum(100)  # 使用百分比
        self.current_test_label.setText("0")
        self.test_success_rate_label.setText("0.0%")
        self.avg_improvement_label.setText("0.0%")
    
    def stop_testing(self):
        """停止测试"""
        if self.trainer:
            self.trainer.stop_training()  # 这会停止测试
        
        # 更新按钮状态
        self.start_test_btn.setEnabled(True)
        self.stop_test_btn.setEnabled(False)
    
    def pause_training(self):
        """暂停训练"""
        if self.trainer:
            self.trainer.pause_training()
        
        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(True)
        self.training_timer.stop()
    
    def resume_training(self):
        """恢复训练"""
        if self.trainer:
            self.trainer.resume_training()
        
        self.pause_btn.setEnabled(True)
        self.resume_btn.setEnabled(False)
        self.training_timer.start(1000)
    
    def stop_training(self):
        """停止训练"""
        if self.trainer:
            self.trainer.stop_training()
        
        self.training_timer.stop()
        
        # 更新按钮状态
        self.start_btn.setEnabled(True)
        self.continue_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.resume_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.start_test_btn.setEnabled(True)
    
    def save_checkpoint(self):
        """保存检查点"""
        if not self.trainer:
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Checkpoint", 
            f"checkpoint_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth",
            "PyTorch Files (*.pth)"
        )
        
        if filename:
            episode = len(self.trainer.episode_rewards)
            self.trainer.agent.save_checkpoint(os.path.dirname(filename), episode)
            self.update_status(f"Checkpoint saved: {filename}", "info")
    
    def load_checkpoint(self):
        """加载检查点"""
        if not self.trainer:
            return
        
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load Checkpoint", "",
            "PyTorch Files (*.pth)"
        )
        
        if filename:
            success = self.trainer.agent.load_checkpoint(filename)
            if success:
                # 更新当前episode显示
                if hasattr(self.trainer, 'agent'):
                    current_episodes = self.trainer.agent.training_episodes
                    self.current_total_episodes_label.setText(str(current_episodes))
                    self.current_episode_label.setText(str(current_episodes))
                
                self.update_status(f"Checkpoint loaded: {filename}", "info")
                self.continue_btn.setEnabled(True)
                self.start_test_btn.setEnabled(True)  # 加载模型后启用测试
            else:
                self.update_status(f"Failed to load checkpoint: {filename}", "error")
    
    def save_trajectories(self):
        """保存轨迹"""
        if not self.trainer or not hasattr(self.trainer, 'env'):
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Trajectories",
            f"trajectories_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "JSON Files (*.json)"
        )
        
        if filename:
            self.trainer.env.save_trajectories(filename)
            self.update_status(f"Trajectories saved: {filename}", "info")
    
    def load_trajectories(self):
        """加载轨迹"""
        if not self.trainer or not hasattr(self.trainer, 'env'):
            return
        
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load Trajectories", "",
            "JSON Files (*.json)"
        )
        
        if filename:
            success = self.trainer.env.load_trajectories(filename)
            if success:
                self.update_status(f"Trajectories loaded: {filename}", "info")
                self.update_trajectory_table()
            else:
                self.update_status(f"Failed to load trajectories: {filename}", "error")
    
    def save_test_results(self):
        """保存测试结果"""
        if not self.test_results:
            self.update_status("No test results to save", "warning")
            return
        
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Test Results",
            f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            "JSON Files (*.json)"
        )
        
        if filename:
            try:
                with open(filename, 'w') as f:
                    json.dump(self.test_results, f, indent=2, ensure_ascii=False)
                self.update_status(f"Test results saved: {filename}", "info")
            except Exception as e:
                self.update_status(f"Failed to save test results: {str(e)}", "error")
    
    def load_test_results(self):
        """加载测试结果"""
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load Test Results", "",
            "JSON Files (*.json)"
        )
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    self.test_results = json.load(f)
                self.update_test_results_display(self.test_results)
                self.update_status(f"Test results loaded: {filename}", "info")
                # 切换到测试标签页显示结果
                self.tab_widget.setCurrentIndex(1)
            except Exception as e:
                self.update_status(f"Failed to load test results: {str(e)}", "error")