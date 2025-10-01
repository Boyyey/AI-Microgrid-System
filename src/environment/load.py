import numpy as np
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional, Union, Callable
import pandas as pd

class Load:
    """
    A class representing an electrical load in the microgrid.
    Can model different types of loads with various consumption patterns.
    """
    
    def __init__(
        self,
        name: str,
        load_type: str = 'residential',
        base_power: float = 1.0,  # kW
        daily_variation: Optional[Dict[str, float]] = None,
        weekly_variation: Optional[Dict[str, float]] = None,
        yearly_variation: Optional[Dict[str, float]] = None,
        random_variation: float = 0.1,
        duty_cycle: Optional[Dict[str, Union[float, List[float]]]] = None,
    ):
        """
        Initialize the load with the given parameters.
        
        Args:
            name: Name of the load
            load_type: Type of load ('residential', 'commercial', 'industrial', 'critical')
            base_power: Base power consumption in kW
            daily_variation: Dictionary with 'amplitude' and 'phase' for daily variation
            weekly_variation: Dictionary with 'weekday' and 'weekend' multipliers
            yearly_variation: Dictionary with 'summer' and 'winter' multipliers
            random_variation: Random variation as a fraction of base power (0-1)
            duty_cycle: Dictionary defining duty cycle parameters:
                       - 'on_power': Power when on (kW)
                       - 'off_power': Power when off (kW)
                       - 'on_duration': Hours the load stays on
                       - 'off_duration': Hours the load stays off
                       - 'start_time': Time of day to start the first cycle (HH:MM)
        """
        self.name = name
        self.load_type = load_type
        self.base_power = base_power
        self.random_variation = random_variation
        self.duty_cycle = duty_cycle
        
        # Set default variations based on load type if not provided
        if daily_variation is None:
            if load_type == 'residential':
                self.daily_variation = {'amplitude': 0.5, 'phase': -2}  # Peaks in evening
            elif load_type == 'commercial':
                self.daily_variation = {'amplitude': 0.7, 'phase': 0}  # Peaks during business hours
            elif load_type == 'industrial':
                self.daily_variation = {'amplitude': 0.3, 'phase': 1}  # More constant with some variation
            elif load_type == 'critical':
                self.daily_variation = {'amplitude': 0.1, 'phase': 0}  # Very stable
            else:
                self.daily_variation = {'amplitude': 0.0, 'phase': 0}
        else:
            self.daily_variation = daily_variation
        
        if weekly_variation is None:
            if load_type == 'residential':
                self.weekly_variation = {'weekday': 1.0, 'weekend': 1.2}  # Higher on weekends
            elif load_type == 'commercial':
                self.weekly_variation = {'weekday': 1.0, 'weekend': 0.3}  # Lower on weekends
            else:
                self.weekly_variation = {'weekday': 1.0, 'weekend': 1.0}
        else:
            self.weekly_variation = weekly_variation
        
        if yearly_variation is None:
            if load_type == 'residential':
                self.yearly_variation = {'summer': 1.2, 'winter': 1.1, 'spring': 1.0, 'fall': 1.0}
            elif load_type == 'commercial':
                self.yearly_variation = {'summer': 1.3, 'winter': 1.1, 'spring': 1.0, 'fall': 1.0}
            else:
                self.yearly_variation = {'summer': 1.0, 'winter': 1.0, 'spring': 1.0, 'fall': 1.0}
        else:
            self.yearly_variation = yearly_variation
        
        # Initialize state
        self.current_power = 0.0
        self.last_update = None
        self.duty_cycle_state = 'off'  # 'on' or 'off'
        self.next_switch_time = None
    
    def get_season(self, dt: datetime) -> str:
        """Determine the season based on the date."""
        month = dt.month
        day = dt.day
        
        if (month == 12 and day >= 21) or (month <= 2) or (month == 3 and day < 20):
            return 'winter'
        elif (month == 3 and day >= 20) or (4 <= month <= 5) or (month == 6 and day < 21):
            return 'spring'
        elif (month == 6 and day >= 21) or (7 <= month <= 8) or (month == 9 and day < 23):
            return 'summer'
        else:
            return 'fall'
    
    def get_daily_multiplier(self, dt: datetime) -> float:
        """Calculate the daily variation multiplier."""
        if not self.daily_variation or self.daily_variation['amplitude'] == 0:
            return 1.0
            
        # Calculate hour of day as a float (0-24)
        hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0
        
        # Sine wave with given amplitude and phase
        phase_shift = self.daily_variation.get('phase', 0)
        amplitude = self.daily_variation['amplitude']
        
        # Shift the phase so the peak occurs at 'phase' hours
        # The 2*pi/24 converts hours to radians for the sine function
        daily_var = 1.0 + amplitude * np.sin(2 * np.pi * (hour + phase_shift) / 24.0)
        
        return max(0.1, daily_var)  # Ensure non-negative
    
    def get_weekly_multiplier(self, dt: datetime) -> float:
        """Calculate the weekly variation multiplier."""
        if not self.weekly_variation:
            return 1.0
            
        if dt.weekday() >= 5:  # Saturday (5) or Sunday (6)
            return self.weekly_variation.get('weekend', 1.0)
        else:
            return self.weekly_variation.get('weekday', 1.0)
    
    def get_yearly_multiplier(self, dt: datetime) -> float:
        """Calculate the yearly variation multiplier based on season."""
        if not self.yearly_variation:
            return 1.0
            
        season = self.get_season(dt)
        return self.yearly_variation.get(season, 1.0)
    
    def update_duty_cycle(self, dt: datetime) -> None:
        """Update the duty cycle state if needed."""
        if not self.duty_cycle:
            return
            
        if self.next_switch_time is None:
            # Initialize the duty cycle
            start_time = datetime.strptime(self.duty_cycle.get('start_time', '00:00'), '%H:%M').time()
            start_dt = datetime.combine(dt.date(), start_time)
            if dt.time() >= start_time:
                self.duty_cycle_state = 'on'
                self.next_switch_time = start_dt + timedelta(hours=self.duty_cycle.get('on_duration', 1.0))
            else:
                self.duty_cycle_state = 'off'
                self.next_switch_time = start_dt
        elif dt >= self.next_switch_time:
            # Toggle the state and schedule the next switch
            if self.duty_cycle_state == 'on':
                self.duty_cycle_state = 'off'
                self.next_switch_time += timedelta(hours=self.duty_cycle.get('off_duration', 1.0))
            else:
                self.duty_cycle_state = 'on'
                self.next_cycle_start = dt
                self.next_switch_time += timedelta(hours=self.duty_cycle.get('on_duration', 1.0))
    
    def get_power(self, dt: Optional[datetime] = None) -> float:
        """
        Calculate the current power consumption of the load.
        
        Args:
            dt: Datetime for the calculation. If None, uses current time.
            
        Returns:
            Power consumption in kW
        """
        if dt is None:
            dt = datetime.now()
        
        # Update duty cycle state if applicable
        if self.duty_cycle:
            self.update_duty_cycle(dt)
        
        # Calculate base power with variations
        power = self.base_power
        
        # Apply daily, weekly, and yearly variations
        power *= self.get_daily_multiplier(dt)
        power *= self.get_weekly_multiplier(dt)
        power *= self.get_yearly_multiplier(dt)
        
        # Apply duty cycle if active
        if self.duty_cycle:
            if self.duty_cycle_state == 'on':
                power = self.duty_cycle.get('on_power', power)
            else:
                power = self.duty_cycle.get('off_power', 0.0)
        
        # Add random variation
        if self.random_variation > 0:
            variation = 1.0 + np.random.uniform(
                -self.random_variation, 
                self.random_variation
            )
            power *= variation
        
        self.current_power = max(0, power)  # Ensure non-negative
        self.last_update = dt
        
        return self.current_power
    
    def reset(self) -> None:
        """Reset the load to its initial state."""
        self.current_power = 0.0
        self.last_update = None
        self.duty_cycle_state = 'off'
        self.next_switch_time = None


class LoadAggregator:
    """
    A class to aggregate multiple loads and manage them as a single entity.
    """
    
    def __init__(self, name: str = "Aggregated Load"):
        """
        Initialize the load aggregator.
        
        Args:
            name: Name of the load aggregator
        """
        self.name = name
        self.loads: Dict[str, Load] = {}
    
    def add_load(self, load: Load) -> None:
        """
        Add a load to the aggregator.
        
        Args:
            load: Load instance to add
        """
        if load.name in self.loads:
            raise ValueError(f"Load with name '{load.name}' already exists in the aggregator")
        self.loads[load.name] = load
    
    def remove_load(self, name: str) -> None:
        """
        Remove a load from the aggregator.
        
        Args:
            name: Name of the load to remove
        """
        if name in self.loads:
            del self.loads[name]
    
    def get_power(self, dt: Optional[datetime] = None) -> float:
        """
        Get the total power consumption of all loads.
        
        Args:
            dt: Datetime for the calculation. If None, uses current time.
            
        Returns:
            Total power consumption in kW
        """
        if dt is None:
            dt = datetime.now()
            
        total_power = 0.0
        for load in self.loads.values():
            total_power += load.get_power(dt)
            
        return total_power
    
    def reset(self) -> None:
        """Reset all loads in the aggregator."""
        for load in self.loads.values():
            load.reset()
