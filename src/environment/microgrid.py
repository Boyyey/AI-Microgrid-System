import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import pandas as pd
from datetime import datetime, timedelta
import plotly.graph_objects as go
from dataclasses import dataclass, field
from enum import Enum, auto

# Import components
from .battery import Battery, BatterySystem
from .wind import WindFarm
from .ev_charger import EVFleet

class ControlMode(Enum):
    """Operation modes for the microgrid controller."""
    ECONOMIC = auto()
    EMISSIONS = auto()
    ISLANDED = auto()
    GRID_SUPPORT = auto()

@dataclass
class MicrogridConfig:
    """Configuration parameters for the microgrid."""
    # Solar configuration
    solar_capacity: float = 100.0  # kW
    
    # Battery configuration
    battery_capacity: float = 200.0  # kWh
    battery_efficiency: float = 0.95
    initial_soc: float = 0.5
    
    # Grid configuration
    max_grid_power: float = 50.0  # kW
    grid_import_price: float = 0.15  # $/kWh
    grid_export_price: float = 0.10  # $/kWh
    
    # Time configuration
    time_step: float = 1.0  # hours
    
    # Wind configuration
    wind_capacity: float = 200.0  # kW
    
    # EV charging configuration
    num_ev_chargers: int = 5
    ev_charger_power: float = 22.0  # kW per charger
    
    # Control settings
    control_mode: ControlMode = ControlMode.ECONOMIC
    
    # Advanced settings
    enable_forecasting: bool = True
    forecast_horizon: int = 24  # hours
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {k: v for k, v in self.__dict__.items() 
                if not k.startswith('_')}

class Microgrid:
    """
    A class representing a microgrid system with multiple generation sources,
    storage systems, and loads including EV charging infrastructure.
    """
    
    def __init__(
        self,
        config: Optional[MicrogridConfig] = None,
        solar_capacity: Optional[float] = None,  # For backward compatibility
        battery_capacity: Optional[float] = None,
        battery_efficiency: Optional[float] = None,
        initial_soc: Optional[float] = None,
        max_grid_power: Optional[float] = None,
        time_step: Optional[float] = None
    ):
        """
        Initialize the microgrid with the given parameters.
        
        Args:
            config: Microgrid configuration object
            solar_capacity: Maximum solar power output in kW (deprecated, use config)
            battery_capacity: Battery capacity in kWh (deprecated, use config)
            battery_efficiency: Round-trip efficiency (0-1) (deprecated, use config)
            initial_soc: Initial state of charge (0-1) (deprecated, use config)
            max_grid_power: Max grid power in kW (deprecated, use config)
            time_step: Simulation time step in hours (deprecated, use config)
        """
        # Initialize configuration
        self.config = config if config is not None else MicrogridConfig()
        
        # Handle deprecated parameters (for backward compatibility)
        if solar_capacity is not None:
            self.config.solar_capacity = solar_capacity
        if battery_capacity is not None:
            self.config.battery_capacity = battery_capacity
        if battery_efficiency is not None:
            self.config.battery_efficiency = battery_efficiency
        if initial_soc is not None:
            self.config.initial_soc = initial_soc
        if max_grid_power is not None:
            self.config.max_grid_power = max_grid_power
        if time_step is not None:
            self.config.time_step = time_step
        
        # Initialize components
        self._initialize_components()
        
        # State variables
        self.current_time = datetime.now()
        self.current_step = 0
        self.operating_mode = self.config.control_mode
        
        # Initialize metrics
        self._initialize_metrics()
        
    def _initialize_components(self):
        """Initialize all microgrid components."""
        # Initialize battery system
        self.battery_system = BatterySystem([
            Battery(
                capacity=self.config.battery_capacity,
                efficiency=self.config.battery_efficiency,
                initial_soc=self.config.initial_soc,
                name=f'battery_{i}'
            ) for i in range(1)  # Start with one battery, can be extended
        ])
        
        # Initialize wind farm
        self.wind_farm = WindFarm([
            {
                'capacity': self.config.wind_capacity,
                'cut_in_speed': 3.0,
                'rated_speed': 12.0,
                'cut_out_speed': 25.0,
                'hub_height': 80.0,
                'rotor_diameter': 52.0
            }
        ], layout=np.array([[0, 0]]))  # Single turbine at origin
        
        # Initialize EV fleet
        self.ev_fleet = EVFleet(
            num_chargers=self.config.num_ev_chargers,
            charger_power=self.config.ev_charger_power
        )
        
        # Initialize loads
        self.loads: Dict[str, Dict[str, float]] = {}
        self.current_load = 0.0
        
        # Grid connection
        self.grid_import = 0.0
        self.grid_export = 0.0
        self.grid_import_cost = 0.0
        self.grid_export_revenue = 0.0
        
        # Generation
        self.solar_generation = 0.0
        self.wind_generation = 0.0
        
        # Forecasts
        self.forecasts = {
            'solar': [],
            'wind': [],
            'load': [],
            'ev': [],
            'price': []
        }
        
    def _initialize_metrics(self):
        """Initialize metrics tracking."""
        self.metrics = {
            # Timestamp and state
            'timestamp': [],
            'step': [],
            'operating_mode': [],
            
            # Generation
            'solar_generation': [],
            'wind_generation': [],
            'total_generation': [],
            
            # Load
            'base_load': [],
            'ev_load': [],
            'total_load': [],
            
            # Storage
            'battery_soc': [],
            'battery_power': [],
            'battery_energy': [],
            
            # Grid
            'grid_import': [],
            'grid_export': [],
            'grid_import_cost': [],
            'grid_export_revenue': [],
            'net_grid_cost': [],
            
            # Performance
            'renewable_penetration': [],
            'self_consumption': [],
            'autonomy': [],
            'unmet_demand': [],
            'curtailed_energy': [],
            
            # EV specific
            'ev_charging_power': [],
            'num_charging_vehicles': [],
            'ev_energy_delivered': [],
            
            # Financial
            'operating_cost': [],
            'revenue': [],
            'profit': []
        }
    
    def add_load(self, name: str, profile: Union[float, List[float]], 
                is_controllable: bool = False, priority: int = 1) -> None:
        """
        Add a load to the microgrid.
        
        Args:
            name: Unique identifier for the load
            profile: Either a constant power value or a list of power values over time
            is_controllable: Whether the load can be controlled (shed or shifted)
            priority: Load shedding priority (1=highest, 5=lowest)
        """
        self.loads[name] = {
            'profile': profile if isinstance(profile, list) else [float(profile)],
            'is_controllable': is_controllable,
            'priority': min(max(1, priority), 5),  # Ensure priority is between 1-5
            'current_power': float(profile[0] if isinstance(profile, list) else profile)
        }
        self._update_total_load()
    
    def _update_total_load(self) -> None:
        """Update the total load based on all connected loads."""
        self.current_load = sum(load['current_power'] for load in self.loads.values())
    
    def update_solar_generation(self, irradiance: float, temperature: float = 25.0) -> None:
        """
        Update solar generation based on irradiance and temperature.
        
        Args:
            irradiance: Solar irradiance in W/m²
            temperature: Ambient temperature in °C
        """
        # Simple model: power = irradiance * capacity * derating_factor
        derating_factor = 0.9 - 0.005 * (temperature - 25)  # Temperature derating
        derating_factor = max(0.1, min(1.0, derating_factor))
        
        self.solar_generation = (irradiance / 1000.0) * self.config.solar_capacity * derating_factor
        self.solar_generation = max(0, self.solar_generation)
    
    def update_wind_generation(self, wind_speed: float, temperature: float = 15.0, 
                             air_density: float = 1.225, wind_direction: float = 0.0) -> None:
        """
        Update wind generation based on wind conditions.
        
        Args:
            wind_speed: Wind speed at hub height in m/s
            temperature: Air temperature in °C
            air_density: Air density in kg/m³
            wind_direction: Wind direction in degrees (0-360, 0 = North)
        """
        self.wind_generation = self.wind_farm.calculate_power_output(
            wind_speed=wind_speed,
            wind_direction=wind_direction,
            temperature=temperature,
            air_density=air_density
        )
    
    def update_ev_fleet(self, current_time: Optional[datetime] = None) -> float:
        """
        Update the EV fleet state and return the current charging load.
        
        Args:
            current_time: Current simulation time (defaults to system time)
        
        Returns:
            Total EV charging load in kW
        """
        if current_time is None:
            current_time = self.current_time
            
        # Update EV fleet state (arrivals, departures, charging)
        self.ev_fleet.step(current_time, self.config.time_step)
        
        # Get current charging load
        ev_load = self.ev_fleet.get_total_charging_power()
        
        # Update metrics
        self.metrics['ev_charging_power'].append(ev_load)
        self.metrics['num_charging_vehicles'].append(
            sum(1 for c in self.ev_fleet.chargers if c.connected_vehicle is not None)
        )
        
        return ev_load
    
    def step(self, action: Dict[str, Any], 
            timestamp: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Advance the simulation by one time step.
        
        Args:
            action: Dictionary containing control actions:
                - 'battery_charge': List of charge/discharge powers for each battery (kW)
                - 'ev_charging': List of charging rates for each EV charger (0-1)
                - 'load_control': Dictionary of load control actions
            timestamp: Current timestamp for logging
        
        Returns:
            Dictionary of metrics for the current time step
        """
        # Update time
        self.current_step += 1
        self.current_time = timestamp if timestamp is not None else self.current_time + timedelta(
            hours=self.config.time_step)
        
        # Update system state
        ev_load = self.update_ev_fleet(self.current_time)
        
        # Apply control actions
        battery_power = self._apply_battery_actions(action.get('battery_charge', [0.0]))
        self._apply_ev_charging_actions(action.get('ev_charging', []))
        
        # Calculate total generation and load
        total_generation = self.solar_generation + self.wind_generation
        total_load = self.current_load + ev_load
        
        # Calculate power balance
        net_power = total_generation + battery_power - total_load
        
        # Handle grid interaction based on operating mode
        self._manage_grid_interaction(net_power)
        
        # Update metrics
        metrics = self._update_metrics(total_generation, total_load, battery_power, ev_load)
        
        return metrics
    
    def _apply_battery_actions(self, battery_actions: List[float]) -> float:
        """Apply battery charge/discharge actions."""
        total_battery_power = 0.0
        
        for i, action in enumerate(battery_actions):
            if i < len(self.battery_system.batteries):
                battery = self.battery_system.batteries[i]
                try:
                    power = float(action)
                    battery_power = battery.step(power, self.config.time_step)
                    total_battery_power += battery_power if isinstance(battery_power, (int, float)) else 0.0
                except Exception as e:
                    print(f"Error applying battery action {i}: {e}")
        
        return total_battery_power
    
    def _apply_ev_charging_actions(self, ev_actions: List[float]) -> None:
        """Apply EV charging actions."""
        for i, action in enumerate(ev_actions):
            if i < len(self.ev_fleet.chargers):
                try:
                    rate = float(action)
                    self.ev_fleet.chargers[i].set_charging_rate(rate)
                except Exception as e:
                    print(f"Error applying EV charging action {i}: {e}")
    
    def _manage_grid_interaction(self, net_power: float) -> None:
        """Manage grid interaction based on operating mode."""
        if net_power < 0:
            # Power deficit - import from grid
            self.grid_import = min(abs(net_power), self.config.max_grid_power)
            self.grid_export = 0.0
            self.unmet_demand = max(0, abs(net_power) - self.grid_import)
        else:
            # Power surplus - export to grid or curtail
            self.grid_import = 0.0
            self.grid_export = min(net_power, self.config.max_grid_power)
            self.curtailed_energy = max(0, net_power - self.grid_export)
        
        # Calculate costs and revenue
        self.grid_import_cost = self.grid_import * self.config.grid_import_price * self.config.time_step
        self.grid_export_revenue = self.grid_export * self.config.grid_export_price * self.config.time_step
    
    def _update_metrics(self, total_generation: float, total_load: float, 
                       battery_power: float, ev_load: float) -> Dict[str, Any]:
        """Update metrics and return current step metrics."""
        # Calculate performance metrics
        renewable_generation = self.solar_generation + self.wind_generation
        renewable_penetration = (renewable_generation / total_load) if total_load > 0 else 0.0
        
        self_consumption = min(renewable_generation, total_load)
        self_consumption_ratio = (self_consumption / renewable_generation) if renewable_generation > 0 else 0.0
        
        autonomy = (1 - (self.grid_import / total_load)) if total_load > 0 else 1.0
        
        # Update metrics
        metrics = {
            # Timestamp and state
            'timestamp': self.current_time,
            'step': self.current_step,
            'operating_mode': self.operating_mode.name,
            
            # Generation
            'solar_generation': self.solar_generation,
            'wind_generation': self.wind_generation,
            'total_generation': total_generation,
            
            # Load
            'base_load': self.current_load,
            'ev_load': ev_load,
            'total_load': total_load,
            
            # Storage
            'battery_soc': self.battery_system.get_average_soc(),
            'battery_power': battery_power,
            'battery_energy': self.battery_system.get_total_energy(),
            
            # Grid
            'grid_import': self.grid_import,
            'grid_export': self.grid_export,
            'grid_import_cost': self.grid_import_cost,
            'grid_export_revenue': self.grid_export_revenue,
            'net_grid_cost': self.grid_import_cost - self.grid_export_revenue,
            
            # Performance
            'renewable_penetration': renewable_penetration,
            'self_consumption': self_consumption_ratio,
            'autonomy': autonomy,
            'unmet_demand': getattr(self, 'unmet_demand', 0.0),
            'curtailed_energy': getattr(self, 'curtailed_energy', 0.0),
            
            # Financial
            'operating_cost': self.grid_import_cost,
            'revenue': self.grid_export_revenue,
            'profit': -self.grid_import_cost + self.grid_export_revenue
        }
        
        # Update metrics history
        for key, value in metrics.items():
            if key in self.metrics:
                self.metrics[key].append(value)
        
        return metrics
    
    def reset(self) -> None:
        """Reset the microgrid to its initial state."""
        # Reset components
        for battery in self.battery_system.batteries:
            battery.reset()
        
        # Reset state variables
        self.current_time = datetime.now()
        self.current_step = 0
        self.grid_import = 0.0
        self.grid_export = 0.0
        self.grid_import_cost = 0.0
        self.grid_export_revenue = 0.0
        self.solar_generation = 0.0
        self.wind_generation = 0.0
        
        # Reset EV fleet
        self.ev_fleet.reset()
        
        # Clear metrics
        self._initialize_metrics()
    
    def get_metrics_dataframe(self) -> pd.DataFrame:
        """Return the collected metrics as a pandas DataFrame."""
        return pd.DataFrame(self.metrics)
    
    def get_current_state(self) -> Dict[str, Any]:
        """Get the current state of the microgrid."""
        battery_socs = [b.soc for b in self.battery_system.batteries]
        avg_battery_soc = sum(battery_socs) / len(battery_socs) if battery_socs else 0.5
        
        return {
            'timestamp': self.current_time,
            'solar_generation': self.solar_generation,
            'wind_generation': self.wind_generation,
            'total_load': self.current_load,
            'battery_soc': avg_battery_soc,  # Return average SOC for the controller
            'battery_socs': battery_socs,    # Keep individual SOCs for monitoring
            'battery_power': [b.current_power for b in self.battery_system.batteries],
            'grid_import': self.grid_import,
            'grid_export': self.grid_export,
            'ev_charging_power': sum(c.current_power for c in self.ev_fleet.chargers),
            'num_charging_vehicles': sum(1 for c in self.ev_fleet.chargers if c.connected_vehicle)
        }
    
    def generate_forecasts(self) -> Dict[str, np.ndarray]:
        """Generate forecasts for renewable generation and load."""
        if not self.config.enable_forecasting:
            return {}
            
        # Simple forecasting: use current values with some noise
        horizon = self.config.forecast_horizon
        np.random.seed(int(self.current_time.timestamp()))
        
        # Solar forecast (diurnal pattern)
        hours = np.arange(horizon)
        solar_forecast = self.solar_generation * (0.8 + 0.4 * np.sin(2 * np.pi * (hours % 24) / 24))
        solar_forecast = np.maximum(0, solar_forecast * (0.9 + 0.2 * np.random.rand(horizon)))
        
        # Wind forecast (more persistent with some noise)
        wind_forecast = self.wind_generation * (0.9 + 0.2 * np.random.randn(horizon))
        wind_forecast = np.maximum(0, wind_forecast)
        
        # Load forecast (diurnal pattern + noise)
        load_forecast = self.current_load * (0.9 + 0.2 * np.sin(2 * np.pi * (hours % 24) / 24))
        load_forecast = load_forecast * (0.95 + 0.1 * np.random.rand(horizon))
        
        # Price forecast (time-of-use)
        hour_of_day = (hours + self.current_time.hour) % 24
        price_forecast = np.where(
            (hour_of_day >= 7) & (hour_of_day < 21),  # Peak hours
            self.config.grid_import_price * 1.5,      # Higher price during peak
            self.config.grid_import_price * 0.8       # Lower price off-peak
        )
        
        # Update forecasts
        self.forecasts = {
            'solar': solar_forecast,
            'wind': wind_forecast,
            'load': load_forecast,
            'price': price_forecast,
            'ev': [0] * horizon  # Placeholder for EV forecast
        }
        
        return self.forecasts
    
    def get_visualization_data(self) -> Dict[str, Any]:
        """Prepare data for visualization."""
        df = self.get_metrics_dataframe()
        
        # Create power balance figure
        power_fig = go.Figure()
        
        # Add generation traces
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['solar_generation'],
            name='Solar Generation', stackgroup='generation',
            line=dict(color='#FFD700')
        ))
        
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['wind_generation'],
            name='Wind Generation', stackgroup='generation',
            line=dict(color='#4682B4')
        ))
        
        # Add load traces
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['base_load'],
            name='Base Load', line=dict(color='#FF6B6B')
        ))
        
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['ev_load'],
            name='EV Load', line=dict(color='#4ECDC4')
        ))
        
        # Add battery power (positive for discharge, negative for charge)
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['battery_power'],
            name='Battery Power', line=dict(color='#2E8B57')
        ))
        
        # Add grid import/export
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['grid_import'],
            name='Grid Import', line=dict(color='#FF6347', dash='dash')
        ))
        
        power_fig.add_trace(go.Scatter(
            x=df['timestamp'], y=df['grid_export'],
            name='Grid Export', line=dict(color='#32CD32', dash='dash')
        ))
        
        # Update layout
        power_fig.update_layout(
            title='Microgrid Power Balance',
            xaxis_title='Time',
            yaxis_title='Power (kW)',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            hovermode='x unified'
        )
        
        # Create metrics summary
        latest = df.iloc[-1] if len(df) > 0 else {}
        
        metrics = {
            'renewable_penetration': latest.get('renewable_penetration', 0) * 100,
            'self_consumption': latest.get('self_consumption', 0) * 100,
            'autonomy': latest.get('autonomy', 0) * 100,
            'battery_soc': latest.get('battery_soc', 0) * 100,
            'total_cost': df['operating_cost'].sum(),
            'total_revenue': df['revenue'].sum(),
            'net_cost': df['operating_cost'].sum() - df['revenue'].sum()
        }
        
        return {
            'power_figure': power_fig,
            'metrics': metrics,
            'battery_soc': df[['timestamp', 'battery_soc']],
            'renewable_share': df[['timestamp', 'renewable_penetration']],
            'financials': df[['timestamp', 'operating_cost', 'revenue', 'net_grid_cost']]
        }
