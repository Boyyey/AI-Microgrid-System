from typing import Dict, Any, Optional
from datetime import datetime, time
import numpy as np

from .base_controller import BaseController

class RuleBasedController(BaseController):
    """
    A rule-based controller for microgrid energy management.
    Implements a set of heuristic rules to control the battery and grid interaction.
    """
    
    def __init__(
        self,
        battery_soc_high: float = 0.8,
        battery_soc_low: float = 0.3,
        peak_hours: tuple[tuple[int, int], tuple[int, int]] = ((17, 21), (7, 10)),
        peak_export_price: float = 0.1,  # $/kWh for selling to grid during peak
        off_peak_import_price: float = 0.15,  # $/kWh for buying from grid off-peak
        peak_import_price: float = 0.25,  # $/kWh for buying from grid during peak
        **kwargs
    ):
        """
        Initialize the rule-based controller.
        
        Args:
            battery_soc_high: Target high state of charge (0-1)
            battery_soc_low: Target low state of charge (0-1)
            peak_hours: List of (start_hour, end_hour) tuples for peak pricing periods
            peak_export_price: Price received for exporting to grid during peak ($/kWh)
            off_peak_import_price: Price paid for importing from grid off-peak ($/kWh)
            peak_import_price: Price paid for importing from grid during peak ($/kWh)
            **kwargs: Additional parameters for the base controller
        """
        super().__init__(**kwargs)
        self.battery_soc_high = battery_soc_high
        self.battery_soc_low = battery_soc_low
        self.peak_hours = peak_hours
        self.peak_export_price = peak_export_price
        self.off_peak_import_price = off_peak_import_price
        self.peak_import_price = peak_import_price
        
        # Initialize state
        self.last_action = {}
    
    def is_peak_hour(self, timestamp: datetime) -> bool:
        """Check if the current time is during peak pricing hours."""
        current_hour = timestamp.hour
        for start_hour, end_hour in self.peak_hours:
            if start_hour <= current_hour < end_hour:
                return True
        return False
    
    def get_action(self, state: Dict[str, Any], timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """
        Compute control actions based on the current state and rules.
        
        Args:
            state: Dictionary containing the current state of the microgrid
            timestamp: Current timestamp (optional)
            
        Returns:
            Dictionary of control actions
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        # Extract state variables
        solar_generation = state.get('solar_generation', 0)
        load_demand = state.get('load_demand', 0)
        battery_soc = state.get('battery_soc', 0.5)
        battery_capacity = state.get('battery_capacity', 100)
        max_charge_rate = state.get('max_charge_rate', float('inf'))
        max_discharge_rate = state.get('max_discharge_rate', float('inf'))
        
        # Calculate net load (positive when load > generation)
        net_load = load_demand - solar_generation
        
        # Get number of batteries
        num_batteries = len(state.get('battery_socs', [1]))
        
        # Initialize actions
        action = {
            'battery_charge': [0.0] * num_batteries,  # List of actions for each battery
            'grid_import': 0.0,                      # Power imported from grid (kW)
            'grid_export': 0.0,                      # Power exported to grid (kW)
        }
        
        # Rule 1: If we have excess solar, charge the battery
        if net_load < 0 and battery_soc < self.battery_soc_high:
            # Charge battery with excess solar (distribute charge across all batteries)
            charge_power = min(-net_load, max_charge_rate)
            charge_per_battery = charge_power / num_batteries
            action['battery_charge'] = [charge_per_battery] * num_batteries
            net_load += charge_power  # Reduce net load by charging power
        
        # Rule 2: If load > generation, discharge battery
        elif net_load > 0 and battery_soc > self.battery_soc_low:
            # Discharge battery to meet load (distribute discharge across all batteries)
            discharge_power = min(net_load, max_discharge_rate, 
                                 battery_soc * battery_capacity / 0.95)  # Don't discharge below min SOC
            discharge_per_battery = discharge_power / num_batteries
            action['battery_charge'] = [-discharge_per_battery] * num_batteries
            net_load -= discharge_power  # Reduce net load by discharging
        
        # Rule 3: If still have excess after battery is full, export to grid
        if net_load < 0:
            action['grid_export'] = -net_load
        
        # Rule 4: If still have unmet demand after battery, import from grid
        elif net_load > 0:
            action['grid_import'] = net_load
        
        # Rule 5: Time-based battery management (pre-charge before peak)
        if self.is_peak_hour(timestamp):
            # If in peak hours, try to maintain higher SOC
            if battery_soc < self.battery_soc_high and net_load < 0:
                # If we have excess solar, charge battery more aggressively (distribute charge)
                charge_power = min(-net_load, max_charge_rate)
                charge_per_battery = charge_power / num_batteries
                action['battery_charge'] = [x + charge_per_battery for x in action['battery_charge']]
                net_load += charge_power
        else:
            # If off-peak, allow battery to discharge more
            if battery_soc > self.battery_soc_low and net_load > 0:
                discharge_power = min(net_load, max_discharge_rate, 
                                    (battery_soc - self.battery_soc_low) * battery_capacity / 0.95)
                discharge_per_battery = discharge_power / num_batteries
                action['battery_charge'] = [x - discharge_per_battery for x in action['battery_charge']]
                net_load -= discharge_power
        
        # Store last action for reference
        self.last_action = action
        
        return action
    
    def reset(self) -> None:
        """Reset the controller's internal state."""
        self.last_action = {}


class GreedyController(RuleBasedController):
    """
    A greedy controller that tries to minimize costs based on current prices.
    Extends the basic rule-based controller with price-aware optimization.
    """
    
    def __init__(
        self,
        battery_soc_high: float = 0.9,
        battery_soc_low: float = 0.2,
        peak_hours: tuple[tuple[int, int], tuple[int, int]] = ((17, 21), (7, 10)),
        peak_export_price: float = 0.1,
        off_peak_import_price: float = 0.12,
        peak_import_price: float = 0.30,
        **kwargs
    ):
        super().__init__(
            battery_soc_high=battery_soc_high,
            battery_soc_low=battery_soc_low,
            peak_hours=peak_hours,
            peak_export_price=peak_export_price,
            off_peak_import_price=off_peak_import_price,
            peak_import_price=peak_import_price,
            **kwargs
        )
    
    def get_action(self, state: Dict[str, Any], timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """
        Compute control actions using a greedy approach based on current prices.
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        # Extract state variables
        solar_generation = state.get('solar_generation', 0)
        load_demand = state.get('load_demand', 0)
        battery_soc = state.get('battery_soc', 0.5)
        battery_capacity = state.get('battery_capacity', 100)
        max_charge_rate = state.get('max_charge_rate', float('inf'))
        max_discharge_rate = state.get('max_discharge_rate', float('inf'))
        
        # Calculate net load (positive when load > generation)
        net_load = load_demand - solar_generation
        
        # Initialize actions
        action = {
            'battery_charge': 0.0,
            'grid_import': 0.0,
            'grid_export': 0.0,
        }
        
        # Get current prices
        is_peak = self.is_peak_hour(timestamp)
        import_price = self.peak_import_price if is_peak else self.off_peak_import_price
        export_price = self.peak_export_price if is_peak else 0.0  # Assume no export payment off-peak
        
        # Calculate battery value (opportunity cost of using battery now vs later)
        battery_value = import_price * 0.9  # Slightly less than import price to prevent excessive cycling
        
        # Decision making based on prices and battery state
        if net_load < 0:  # Excess generation
            # Option 1: Charge battery if it has capacity and value is good
            if battery_soc < self.battery_soc_high:
                charge_power = min(-net_load, max_charge_rate)
                action['battery_charge'] = charge_power
                net_load += charge_power
            
            # Option 2: Export to grid if price is good
            if net_load < 0 and export_price > 0:
                action['grid_export'] = -net_load
                net_load = 0
        
        elif net_load > 0:  # Excess load
            # Option 1: Use battery if it's more valuable than importing
            if battery_soc > self.battery_soc_low and battery_value > import_price * 0.9:
                discharge_power = min(net_load, max_discharge_rate, 
                                    (battery_soc - self.battery_soc_low) * battery_capacity / 0.95)
                action['battery_charge'] = -discharge_power
                net_load -= discharge_power
            
            # Option 2: Import from grid if needed
            if net_load > 0:
                action['grid_import'] = net_load
        
        # Store last action for reference
        self.last_action = action
        
        return action
