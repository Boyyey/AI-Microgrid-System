import numpy as np
from typing import Dict, Any, Optional, Tuple, Union
from datetime import datetime
import gym
from gym import spaces
import torch
import torch.nn as nn
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .base_controller import BaseController

class MicrogridEnv(gym.Env):
    """
    Custom Gym environment for the microgrid control problem.
    This environment wraps the microgrid simulation for RL training.
    """
    
    def __init__(
        self,
        microgrid,  # Reference to the microgrid object
        time_step: float = 1.0,  # hours
        episode_length: int = 24 * 7,  # Number of time steps per episode (1 week)
        normalize_obs: bool = True,
        normalize_actions: bool = True,
        **kwargs
    ):
        """
        Initialize the microgrid environment.
        
        Args:
            microgrid: The microgrid object to control
            time_step: Simulation time step in hours
            episode_length: Number of time steps per episode
            normalize_obs: Whether to normalize observations
            normalize_actions: Whether to normalize actions
            **kwargs: Additional arguments
        """
        super().__init__()
        
        self.microgrid = microgrid
        self.time_step = time_step
        self.episode_length = episode_length
        self.normalize_obs = normalize_obs
        self.normalize_actions = normalize_actions
        
        # Define action and observation spaces
        # Action space: [battery_charge_rate (-1 to 1), grid_import (0 to 1)]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0]),
            high=np.array([1.0, 1.0]),
            dtype=np.float32
        )
        
        # Observation space: [battery_soc, solar_generation, load_demand, hour_of_day, day_of_week]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0, 0]),
            high=np.array([1.0, 1.0, 1.0, 23, 6]),
            dtype=np.float32
        )
        
        # Initialize state
        self.current_step = 0
        self.current_datetime = None
        self.last_observation = None
        
        # For normalization
        self.obs_mean = np.array([0.5, 0.0, 0.0, 12, 3], dtype=np.float32)
        self.obs_std = np.array([0.3, 1.0, 1.0, 6.0, 2.0], dtype=np.float32)
        
    def reset(self, start_datetime: Optional[datetime] = None):
        """
        Reset the environment to start a new episode.
        
        Args:
            start_datetime: Optional datetime to start the episode
            
        Returns:
            Initial observation
        """
        # Reset microgrid state
        self.microgrid.reset()
        
        # Set initial datetime
        if start_datetime is None:
            self.current_datetime = datetime(2023, 1, 1)  # Arbitrary start date
        else:
            self.current_datetime = start_datetime
        
        self.current_step = 0
        
        # Get initial observation
        observation = self._get_observation()
        self.last_observation = observation
        
        return observation
    
    def step(self, action: np.ndarray):
        """
        Execute one time step in the environment.
        
        Args:
            action: Action to take
            
        Returns:
            observation: New observation
            reward: Reward for the action
            done: Whether the episode is done
            info: Additional information
        """
        # Convert normalized actions to actual values
        battery_action, grid_action = self._denormalize_actions(action)
        
        # Create action dictionary for the microgrid
        action_dict = {
            'battery_charge': battery_action,
            'grid_import': grid_action
        }
        
        # Step the microgrid simulation
        metrics = self.microgrid.step(action_dict, self.current_datetime)
        
        # Update datetime
        self.current_datetime += pd.Timedelta(hours=self.time_step)
        self.current_step += 1
        
        # Get new observation
        observation = self._get_observation()
        
        # Calculate reward
        reward = self._calculate_reward(metrics, action_dict)
        
        # Check if episode is done
        done = self.current_step >= self.episode_length
        
        # Additional info
        info = {
            'metrics': metrics,
            'action': action_dict,
            'datetime': self.current_datetime,
            'step': self.current_step
        }
        
        self.last_observation = observation
        return observation, reward, done, info
    
    def _get_observation(self) -> np.ndarray:
        """
        Get the current observation from the environment.
        
        Returns:
            Normalized observation array
        """
        # Get microgrid state
        battery_soc = self.microgrid.battery.soc
        solar_generation = self.microgrid.solar_generation / max(1.0, self.microgrid.solar_capacity)
        load_demand = self.microgrid.current_load / max(1.0, self.microgrid.solar_capacity * 2)  # Normalize
        
        # Get time features
        hour_of_day = self.current_datetime.hour
        day_of_week = self.current_datetime.weekday()
        
        # Create observation array
        observation = np.array([
            battery_soc,
            solar_generation,
            load_demand,
            hour_of_day / 23.0,  # Normalize to [0, 1]
            day_of_week / 6.0    # Normalize to [0, 1]
        ], dtype=np.float32)
        
        # Normalize observation if needed
        if self.normalize_obs:
            observation = (observation - self.obs_mean) / (self.obs_std + 1e-8)
        
        return observation
    
    def _denormalize_actions(self, action: np.ndarray) -> Tuple[float, float]:
        """
        Convert normalized actions to actual control values.
        
        Args:
            action: Normalized action array from the agent
            
        Returns:
            Tuple of (battery_charge, grid_import) in actual units
        """
        battery_action, grid_action = action
        
        # Denormalize battery action (-1 to 1) to actual charge/discharge rate
        max_charge = self.microgrid.battery.get_max_charge_power(self.time_step)
        max_discharge = self.microgrid.battery.get_max_discharge_power(self.time_step)
        
        if battery_action >= 0:
            # Charging
            battery_power = battery_action * max_charge
        else:
            # Discharging
            battery_power = battery_action * max_discharge
        
        # Grid import is between 0 and max grid power
        grid_import = grid_action * self.microgrid.max_grid_power
        
        return battery_power, grid_import
    
    def _calculate_reward(self, metrics: Dict[str, float], action: Dict[str, float]) -> float:
        """
        Calculate the reward based on the current state and action.
        
        Args:
            metrics: Dictionary of microgrid metrics
            action: Dictionary of actions taken
            
        Returns:
            Reward value
        """
        # Cost components
        grid_cost = metrics.get('grid_import', 0.0) * self._get_grid_price(self.current_datetime)
        unmet_penalty = metrics.get('unmet_demand', 0.0) * 10.0  # High penalty for unmet demand
        battery_cycle_cost = abs(action.get('battery_charge', 0.0)) * 0.01  # Small cost for battery cycling
        
        # Renewable utilization bonus
        solar_utilization = min(1.0, metrics.get('solar_generation', 0.0) / max(1.0, self.microgrid.solar_capacity))
        renewable_bonus = solar_utilization * 0.1
        
        # Calculate total reward (negative cost)
        reward = - (grid_cost + unmet_penalty + battery_cycle_cost) + renewable_bonus
        
        return float(reward)
    
    def _get_grid_price(self, dt: datetime) -> float:
        """
        Get the current grid electricity price based on time of use.
        
        Args:
            dt: Current datetime
            
        Returns:
            Electricity price in $/kWh
        """
        hour = dt.hour
        
        # Simple time-of-use pricing
        if 7 <= hour < 19:  # Daytime
            return 0.20  # $/kWh
        elif 19 <= hour < 23:  # Evening peak
            return 0.30  # $/kWh
        else:  # Night
            return 0.12  # $/kWh


class RLController(BaseController):
    """
    A reinforcement learning-based controller for microgrid energy management.
    Wraps a trained RL model from Stable Baselines3.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_class: str = 'PPO',
        device: str = 'auto',
        **kwargs
    ):
        """
        Initialize the RL controller.
        
        Args:
            model_path: Path to a pre-trained model (optional)
            model_class: RL algorithm class ('PPO', 'SAC', 'TD3')
            device: Device to run the model on ('cpu', 'cuda', or 'auto')
            **kwargs: Additional arguments for the RL model
        """
        super().__init__(**kwargs)
        
        self.model_path = model_path
        self.model_class = model_class
        self.device = device
        self.model = None
        self.env = None
        
        # Initialize the RL model if a path is provided
        if model_path is not None:
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        """
        Load a pre-trained RL model.
        
        Args:
            model_path: Path to the saved model
        """
        model_class_map = {
            'PPO': PPO,
            'SAC': SAC,
            'TD3': TD3
        }
        
        if self.model_class not in model_class_map:
            raise ValueError(f"Unsupported model class: {self.model_class}")
        
        # Load the model
        self.model = model_class_map[self.model_class].load(
            model_path,
            device=self.device
        )
        
        # Get the environment for observation normalization
        if hasattr(self.model, 'env') and self.model.env is not None:
            self.env = self.model.env
    
    def get_action(self, state: Dict[str, Any], timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """
        Get the control action from the RL model.
        
        Args:
            state: Dictionary containing the current state of the microgrid
            timestamp: Current timestamp (optional)
            
        Returns:
            Dictionary of control actions
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Convert state to observation space
        observation = self._state_to_observation(state, timestamp)
        
        # Get action from the model
        action, _ = self.model.predict(observation, deterministic=True)
        
        # Convert action to control signals
        control_action = self._action_to_control(action, state)
        
        return control_action
    
    def _state_to_observation(self, state: Dict[str, Any], timestamp: Optional[datetime] = None) -> np.ndarray:
        """
        Convert microgrid state to observation array for the RL model.
        
        Args:
            state: Dictionary of microgrid state variables
            timestamp: Current timestamp
            
        Returns:
            Observation array
        """
        if timestamp is None:
            timestamp = datetime.now()
               
        # Extract state variables
        battery_soc = state.get('battery_soc', 0.5)
        solar_generation = state.get('solar_generation', 0.0)
        load_demand = state.get('load_demand', 0.0)
        
        # Create observation array
        observation = np.array([
            battery_soc,
            solar_generation / max(1.0, state.get('solar_capacity', 1.0)),
            load_demand / max(1.0, state.get('solar_capacity', 1.0) * 2),
            timestamp.hour / 23.0,
            timestamp.weekday() / 6.0
        ], dtype=np.float32)
        
        return observation
    
    def _action_to_control(self, action: np.ndarray, state: Dict[str, Any]) -> Dict[str, float]:
        """
        Convert RL model action to control signals for the microgrid.
        
        Args:
            action: Action array from the RL model
            state: Current microgrid state
            
        Returns:
            Dictionary of control actions
        """
        # Get battery limits
        max_charge = state.get('max_charge_rate', float('inf'))
        max_discharge = state.get('max_discharge_rate', float('inf'))
        battery_soc = state.get('battery_soc', 0.5)
        battery_capacity = state.get('battery_capacity', 100.0)
        
        # Denormalize battery action
        battery_action = action[0]  # [-1, 1]
        if battery_action >= 0:
            battery_power = battery_action * max_charge
        else:
            battery_power = battery_action * max_discharge
        
        # Denormalize grid action
        grid_import = action[1] * state.get('max_grid_power', 100.0)  # [0, max_grid_power]
        
        # Create control action dictionary
        control_action = {
            'battery_charge': float(battery_power),
            'grid_import': float(grid_import),
            'grid_export': 0.0  # Handled by the microgrid based on net generation
        }
        
        return control_action
    
    def train(
        self,
        env: 'MicrogridEnv',
        total_timesteps: int = 100000,
        eval_env: Optional['MicrogridEnv'] = None,
        log_dir: str = './logs',
        **kwargs
    ) -> None:
        """
        Train the RL model.
        
        Args:
            env: Training environment
            total_timesteps: Total number of timesteps to train for
            eval_env: Optional environment for evaluation
            log_dir: Directory to save logs and models
            **kwargs: Additional arguments for the RL model
        """
        # Create the model if it doesn't exist
        if self.model is None:
            model_class_map = {
                'PPO': PPO,
                'SAC': SAC,
                'TD3': TD3
            }
            
            if self.model_class not in model_class_map:
                raise ValueError(f"Unsupported model class: {self.model_class}")
            
            # Initialize the model
            self.model = model_class_map[self.model_class](
                'MlpPolicy',
                env,
                verbose=1,
                device=self.device,
                **kwargs
            )
        
        # Set up callbacks
        callbacks = []
        
        if eval_env is not None:
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=f"{log_dir}/best_model",
                log_path=f"{log_dir}/evaluations",
                eval_freq=10000,
                deterministic=True,
                render=False
            )
            callbacks.append(eval_callback)
        
        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks if callbacks else None
        )
    
    def save(self, path: str) -> None:
        """
        Save the trained model.
        
        Args:
            path: Path to save the model to
        """
        if self.model is not None:
            self.model.save(path)
        else:
            raise RuntimeError("No model to save. Train or load a model first.")
    
    def reset(self) -> None:
        """Reset the controller's internal state."""
        if hasattr(self.model, 'reset'):
            self.model.reset()
