import numpy as np
from typing import Optional, Tuple, Dict, Any
from datetime import datetime

class WindTurbine:
    """
    A class representing a wind turbine for power generation.
    Models the power output based on wind speed and other environmental factors.
    """
    
    def __init__(
        self,
        capacity: float = 100.0,  # kW
        cut_in_speed: float = 3.0,  # m/s
        rated_speed: float = 12.0,  # m/s
        cut_out_speed: float = 25.0,  # m/s
        hub_height: float = 80.0,  # meters
        rotor_diameter: float = 52.0,  # meters
        power_curve: Optional[Dict[float, float]] = None,
        air_density: float = 1.225,  # kg/m³
        **kwargs
    ):
        """
        Initialize the wind turbine with the given parameters.
        
        Args:
            capacity: Rated power capacity in kW
            cut_in_speed: Wind speed at which the turbine starts generating power (m/s)
            rated_speed: Wind speed at which the turbine reaches its rated power (m/s)
            cut_out_speed: Wind speed at which the turbine shuts down for safety (m/s)
            hub_height: Height of the turbine hub above ground level (meters)
            rotor_diameter: Diameter of the turbine rotor (meters)
            power_curve: Optional custom power curve mapping wind speed to power output
            air_density: Air density at the site (kg/m³)
        """
        self.capacity = capacity
        self.cut_in_speed = cut_in_speed
        self.rated_speed = rated_speed
        self.cut_out_speed = cut_out_speed
        self.hub_height = hub_height
        self.rotor_diameter = rotor_diameter
        self.rotor_area = np.pi * (rotor_diameter / 2) ** 2  # m²
        self.air_density = air_density
        
        # Set up power curve (power output as a function of wind speed)
        if power_curve is None:
            # Default power curve (can be overridden)
            self.power_curve = {
                cut_in_speed: 0.0,
                rated_speed * 0.7: 0.2 * capacity,
                rated_speed * 0.8: 0.4 * capacity,
                rated_speed * 0.9: 0.7 * capacity,
                rated_speed: 1.0 * capacity,
                cut_out_speed: 0.0
            }
        else:
            self.power_curve = power_curve
    
    def calculate_power_output(
        self,
        wind_speed: float,
        temperature: float = 20.0,  # °C
        pressure: float = 101.325,  # kPa
        roughness_length: float = 0.1,  # Surface roughness length (m)
        wind_direction: Optional[float] = None,  # degrees (0-360)
        time: Optional[datetime] = None,
        **kwargs
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Calculate the power output of the wind turbine.
        
        Args:
            wind_speed: Wind speed at measurement height (m/s)
            temperature: Air temperature in °C
            pressure: Air pressure in kPa
            roughness_length: Surface roughness length in meters
            wind_direction: Wind direction in degrees (0-360, optional)
            time: Timestamp for time-dependent effects (optional)
            
        Returns:
            Tuple of (power_output, additional_info)
        """
        # Adjust wind speed to hub height using the logarithmic wind profile
        if 'measurement_height' in kwargs:
            z0 = roughness_length  # Surface roughness length
            z = kwargs['measurement_height']  # Measurement height
            zhub = self.hub_height  # Hub height
            
            # Logarithmic wind profile equation
            wind_speed = wind_speed * (np.log(zhub / z0) / np.log(z / z0))
        
        # Check for cut-in and cut-out conditions
        if wind_speed < self.cut_in_speed or wind_speed > self.cut_out_speed:
            return 0.0, {'status': 'stopped'}
        
        # Calculate air density from temperature and pressure (ideal gas law)
        # R_specific = 287.058 J/(kg·K) for dry air
        air_density = (pressure * 1000) / (287.058 * (temperature + 273.15))
        
        # Apply air density correction (power is proportional to air density)
        density_correction = air_density / self.air_density
        
        # Get power output from power curve
        power_output = self._get_power_from_curve(wind_speed)
        
        # Apply air density correction
        power_output *= density_correction
        
        # Apply turbulence intensity effect (if provided)
        if 'turbulence_intensity' in kwargs:
            ti = kwargs['turbulence_intensity']
            # Simple model: reduce output at high turbulence
            power_output *= max(0, 1 - 0.5 * ti)
        
        # Apply icing effect (if temperature is below freezing)
        if temperature < 0:
            # Simple model: reduce output in icing conditions
            power_output *= 0.95  # 5% reduction
        
        # Ensure power output doesn't exceed capacity
        power_output = min(power_output, self.capacity)
        
        # Additional info for diagnostics
        info = {
            'status': 'operating',
            'wind_speed_at_hub': wind_speed,
            'air_density': air_density,
            'density_correction': density_correction,
            'power_output': power_output
        }
        
        return power_output, info
    
    def _get_power_from_curve(self, wind_speed: float) -> float:
        """
        Get power output from the power curve using linear interpolation.
        
        Args:
            wind_speed: Wind speed at hub height (m/s)
            
        Returns:
            Power output in kW
        """
        # Sort the power curve by wind speed
        speeds = sorted(self.power_curve.keys())
        
        # Find the two closest points for interpolation
        if wind_speed <= speeds[0]:
            return self.power_curve[speeds[0]]
        elif wind_speed >= speeds[-1]:
            return self.power_curve[speeds[-1]]
        
        # Linear interpolation
        for i in range(len(speeds) - 1):
            if speeds[i] <= wind_speed <= speeds[i + 1]:
                x0, x1 = speeds[i], speeds[i + 1]
                y0, y1 = self.power_curve[x0], self.power_curve[x1]
                
                # Avoid division by zero
                if x1 == x0:
                    return y0
                
                # Linear interpolation
                return y0 + (y1 - y0) * (wind_speed - x0) / (x1 - x0)
        
        return 0.0
    
    def get_available_power(
        self,
        wind_speed: float,
        temperature: float = 20.0,
        pressure: float = 101.325,
        **kwargs
    ) -> float:
        """
        Get the available power output without any curtailment.
        
        Args:
            wind_speed: Wind speed at hub height (m/s)
            temperature: Air temperature in °C
            pressure: Air pressure in kPa
            
        Returns:
            Available power output in kW
        """
        power, _ = self.calculate_power_output(
            wind_speed=wind_speed,
            temperature=temperature,
            pressure=pressure,
            **kwargs
        )
        return power


class WindFarm:
    """
    A class representing a collection of wind turbines in a wind farm.
    Handles wake effects and other interactions between turbines.
    """
    
    def __init__(
        self,
        turbines: Optional[list[Dict[str, Any]]] = None,
        layout: Optional[np.ndarray] = None,
        **kwargs
    ):
        """
        Initialize the wind farm.
        
        Args:
            turbines: List of turbine configurations
            layout: 2D array of (x, y) positions of turbines (meters)
        """
        self.turbines = []
        self.positions = []
        
        if turbines is not None and layout is not None:
            self.initialize_turbines(turbines, layout)
    
    def initialize_turbines(
        self,
        turbines: list[Dict[str, Any]],
        layout: np.ndarray
    ) -> None:
        """
        Initialize the wind farm with the given turbine configurations and layout.
        
        Args:
            turbines: List of turbine configurations
            layout: 2D array of (x, y) positions (meters)
        """
        self.turbines = [WindTurbine(**turbine) for turbine in turbines]
        self.positions = layout
        
        if len(self.turbines) != len(self.positions):
            raise ValueError("Number of turbines must match number of positions")
    
    def calculate_power_output(
        self,
        wind_speed: float,
        wind_direction: float,
        temperature: float = 20.0,
        pressure: float = 101.325,
        **kwargs
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Calculate the total power output of the wind farm, accounting for wake effects.
        
        Args:
            wind_speed: Wind speed at reference height (m/s)
            wind_direction: Wind direction in degrees (0-360, 0 = North)
            temperature: Air temperature in °C
            pressure: Air pressure in kPa
            
        Returns:
            Tuple of (total_power, additional_info)
        """
        if not self.turbines:
            return 0.0, {}
        
        # Convert wind direction to radians (0 = from North, clockwise)
        wind_dir_rad = np.radians((450 - wind_direction) % 360)
        
        # Initialize arrays to store results
        n_turbines = len(self.turbines)
        power_outputs = np.zeros(n_turbines)
        wind_speeds = np.ones(n_turbines) * wind_speed
        wake_losses = np.zeros(n_turbines)
        
        # Calculate relative positions
        positions = np.array(self.positions)
        x = positions[:, 0]
        y = positions[:, 1]
        
        # Rotate coordinates to align with wind direction
        x_rot = x * np.cos(wind_dir_rad) - y * np.sin(wind_dir_rad)
        y_rot = x * np.sin(wind_dir_rad) + y * np.cos(wind_dir_rad)
        
        # Sort turbines from most upwind to most downwind
        sort_idx = np.argsort(x_rot)
        
        # Calculate wake effects using the Jensen wake model
        for i in sort_idx:
            # Get the current turbine
            turbine = self.turbines[i]
            
            # Calculate power output for this turbine
            power_outputs[i], _ = turbine.calculate_power_output(
                wind_speed=wind_speeds[i],
                temperature=temperature,
                pressure=pressure,
                **kwargs
            )
            
            # Calculate wake effect on downstream turbines
            for j in sort_idx:
                if i == j or x_rot[j] <= x_rot[i]:
                    continue
                
                # Distance between turbines in wind direction
                dx = x_rot[j] - x_rot[i]
                
                # Skip if too far apart
                if dx > 20 * turbine.rotor_diameter:
                    continue
                
                # Lateral distance perpendicular to wind
                dy = abs(y_rot[j] - y_rot[i])
                
                # Calculate wake radius and velocity deficit
                k = 0.04  # Wake decay constant (empirical)
                r0 = turbine.rotor_diameter / 2
                r = r0 + k * dx
                
                # Skip if outside wake
                if dy > r + r0:
                    continue
                
                # Calculate velocity deficit (Jensen model)
                ct = 0.8  # Thrust coefficient (simplified)
                a = 0.5 * (1 - np.sqrt(1 - ct))  # Axial induction factor
                velocity_deficit = (2 * a) / (1 + k * dx / r0)**2
                
                # Apply velocity deficit to downstream turbine
                wind_speeds[j] *= (1 - velocity_deficit)
                wake_losses[j] += velocity_deficit
        
        # Calculate total power and capacity factor
        total_power = np.sum(power_outputs)
        total_capacity = sum(turbine.capacity for turbine in self.turbines)
        capacity_factor = total_power / (total_capacity + 1e-6)
        
        # Prepare additional info
        info = {
            'total_power': float(total_power),
            'capacity_factor': float(capacity_factor),
            'average_wake_loss': float(np.mean(wake_losses)),
            'turbine_power_outputs': power_outputs.tolist(),
            'turbine_wind_speeds': wind_speeds.tolist(),
            'turbine_wake_losses': wake_losses.tolist()
        }
        
        return total_power, info
