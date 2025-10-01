from typing import List, Dict, Optional, Tuple, Union
import numpy as np

class Battery:
    """
    A class representing a battery energy storage system.
    """
    
    def __init__(
        self,
        capacity: float = 200.0,  # kWh
        efficiency: float = 0.95,  # Round-trip efficiency
        initial_soc: float = 0.5,  # Initial state of charge (0-1)
        min_soc: float = 0.1,  # Minimum state of charge (0-1)
        max_soc: float = 0.9,  # Maximum state of charge (0-1)
        max_charge_rate: Optional[float] = None,  # kW, None for unlimited
        max_discharge_rate: Optional[float] = None,  # kW, None for unlimited
        degradation_rate: float = 1e-5,  # Capacity degradation per cycle
        temperature: float = 25.0,  # Operating temperature in °C
        name: str = "battery"
    ):
        """
        Initialize the battery with the given parameters.
        
        Args:
            capacity: Total energy capacity in kWh
            efficiency: Round-trip efficiency (0-1)
            initial_soc: Initial state of charge (0-1)
            min_soc: Minimum allowed state of charge (0-1)
            max_soc: Maximum allowed state of charge (0-1)
            max_charge_rate: Maximum charging power in kW
            max_discharge_rate: Maximum discharging power in kW (positive value)
            degradation_rate: Capacity degradation per cycle (0-1)
            temperature: Operating temperature in °C
            name: Name or identifier for the battery
        """
        self.capacity = capacity
        self.initial_capacity = capacity
        self.efficiency = efficiency
        self.min_soc = min_soc
        self.max_soc = max_soc
        self.max_charge_rate = max_charge_rate
        self.max_discharge_rate = max_discharge_rate
        self.degradation_rate = degradation_rate
        self.temperature = temperature
        self.name = name
        self.cycle_count = 0.0
        self.energy_throughput = 0.0  # Total energy charged/discharged in kWh
        
        # Initialize state
        self.soc = min(max(initial_soc, min_soc), max_soc)  # Clamp to valid range
        self.energy = self.soc * self.capacity
        self.last_soc = self.soc
        self.voltage = self._calculate_voltage()
        self.current_power = 0.0  # Track current power in kW (positive for charging, negative for discharging)
        
    def _calculate_voltage(self) -> float:
        """Calculate the battery voltage based on SOC and temperature."""
        # Simple voltage model (can be replaced with more detailed model)
        # Typical Li-ion voltage range: 3.0V (empty) to 4.2V (full) per cell
        base_voltage = 3.0 + 1.2 * self.soc  # Linear approximation
        
        # Temperature effect (approximate)
        temp_effect = 1.0 + 0.003 * (self.temperature - 25.0)
        return base_voltage * temp_effect
    
    def _update_degradation(self, energy_flow: float) -> None:
        """Update battery degradation based on energy flow."""
        if abs(energy_flow) < 1e-6:
            return
            
        # Update energy throughput (absolute value)
        self.energy_throughput += abs(energy_flow)
        
        # Calculate cycle count based on energy throughput
        self.cycle_count = self.energy_throughput / (2 * self.initial_capacity)
        
        # Update capacity based on cycle count and degradation rate
        self.capacity = self.initial_capacity * (1 - self.degradation_rate * self.cycle_count)
        
        # Ensure capacity doesn't go below a minimum threshold (e.g., 70% of original)
        self.capacity = max(self.capacity, 0.7 * self.initial_capacity)
        
        # Adjust energy to maintain SOC if capacity changes
        soc = self.energy / (self.capacity + 1e-6)
        self.energy = soc * self.capacity
    
    def step(self, power: float, time_step: float, update_degradation: bool = True) -> float:
        """
        Update the battery state based on the power flow.
        
        Args:
            power: Power to charge (>0) or discharge (<0) in kW
            time_step: Time step in hours
            update_degradation: Whether to update degradation model
            
        Returns:
            Tuple of (actual_power, energy_flow)
        """
        self.last_soc = self.soc
        energy_flow = 0.0
        
        # Apply charge/discharge rate limits
        if power > 0:  # Charging
            if self.max_charge_rate is not None:
                power = min(power, self.max_charge_rate)
                
            # Calculate energy to add with efficiency loss
            energy_to_add = power * time_step * self.efficiency**0.5
            max_energy = self.max_soc * self.capacity
            
            # Limit by available capacity
            energy_to_add = min(energy_to_add, max_energy - self.energy)
            
            # Update state
            self.energy += energy_to_add
            actual_power = energy_to_add / (time_step * self.efficiency**0.5)
            energy_flow = energy_to_add
            
        elif power < 0:  # Discharging
            if self.max_discharge_rate is not None:
                power = max(power, -self.max_discharge_rate)
                
            # Calculate energy to remove (account for efficiency when discharging)
            energy_to_remove = -power * time_step * self.efficiency**0.5
            min_energy = self.min_soc * self.capacity
            
            # Limit by available energy
            energy_to_remove = min(energy_to_remove, self.energy - min_energy)
            
            # Update state
            self.energy -= energy_to_remove
            actual_power = -energy_to_remove / (time_step * self.efficiency**0.5)
            energy_flow = -energy_to_remove  # Negative for discharge
            
        else:
            actual_power = 0.0
            energy_flow = 0.0
        
        # Update state of charge
        self.soc = self.energy / (self.capacity + 1e-6)
        
        # Update voltage
        self.voltage = self._calculate_voltage()
        
        # Update degradation model if enabled
        if update_degradation and energy_flow != 0:
            self._update_degradation(energy_flow)
        
        # Store and return actual power flow (negative for discharge, positive for charge)
        self.current_power = actual_power
        return actual_power
    
    def reset(self, initial_soc: Optional[float] = None) -> None:
        """
        Reset the battery to its initial state.
        
        Args:
            initial_soc: Optional SOC to reset to (0-1), defaults to initial_soc
        """
        if initial_soc is not None:
            self.soc = min(max(initial_soc, self.min_soc), self.max_soc)
        self.energy = self.soc * self.capacity
        self.last_soc = self.soc
        self.voltage = self._calculate_voltage()
        self.current_power = 0.0  # Reset current power to zero
    
    def get_available_energy(self) -> float:
        """Get the available energy that can be discharged (kWh)."""
        return max(0, self.energy - self.min_soc * self.capacity)
    
    def get_available_capacity(self) -> float:
        """Get the available capacity that can be charged (kWh)."""
        return max(0, self.max_soc * self.capacity - self.energy)
    
    def get_max_charge_power(self, time_step: float) -> float:
        """Get the maximum charge power for the given time step (kW)."""
        if self.max_charge_rate is None:
            return float('inf')
        return min(
            self.max_charge_rate,
            self.get_available_capacity() / (time_step * self.efficiency**0.5)
        )
    
    def get_max_discharge_power(self, time_step: float) -> float:
        """Get the maximum discharge power for the given time step (kW)."""
        if self.max_discharge_rate is None:
            return float('inf')
        return min(
            self.max_discharge_rate,
            self.get_available_energy() / (time_step * self.efficiency**0.5)
        )
    
    def get_state(self) -> Dict[str, float]:
        """Get the current state of the battery."""
        return {
            'soc': self.soc,
            'energy': self.energy,
            'capacity': self.capacity,
            'voltage': self.voltage,
            'temperature': self.temperature,
            'cycle_count': self.cycle_count,
            'energy_throughput': self.energy_throughput
        }


class BatterySystem:
    """
    A class representing a system of multiple batteries with coordinated control.
    """
    
    def __init__(
        self,
        batteries: Optional[List[Battery]] = None,
        control_strategy: str = 'equal_sharing',  # 'equal_sharing', 'priority', 'soc_balancing'
        **kwargs
    ):
        """
        Initialize the battery system.
        
        Args:
            batteries: List of Battery instances
            control_strategy: Strategy for distributing power among batteries
                - 'equal_sharing': Distribute power equally among all batteries
                - 'priority': Use batteries in order until capacity is reached
                - 'soc_balancing': Distribute power to balance SOCs
        """
        self.batteries = batteries or []
        self.control_strategy = control_strategy
        self._validate_batteries()
    
    def _validate_batteries(self) -> None:
        """Validate that all batteries have compatible parameters."""
        if not self.batteries:
            return
            
        # Check that all batteries have the same voltage characteristics
        voltages = [batt.voltage for batt in self.batteries]
        if max(voltages) - min(voltages) > 1.0:  # More than 1V difference
            print("Warning: Batteries have significantly different voltages")
    
    def add_battery(self, battery: Battery) -> None:
        """Add a battery to the system."""
        self.batteries.append(battery)
        self._validate_batteries()
    
    def get_total_capacity(self) -> float:
        """Get the total capacity of all batteries (kWh)."""
        return sum(batt.capacity for batt in self.batteries)
    
    def get_total_energy(self) -> float:
        """Get the total energy stored in all batteries (kWh)."""
        return sum(batt.energy for batt in self.batteries)
    
    def get_average_soc(self) -> float:
        """Get the average state of charge of all batteries (0-1)."""
        if not self.batteries:
            return 0.0
        total_energy = sum(batt.energy for batt in self.batteries)
        total_capacity = sum(batt.capacity for batt in self.batteries)
        return total_energy / (total_capacity + 1e-6)
    
    def get_max_charge_power(self, time_step: float) -> float:
        """Get the maximum charge power for the system (kW)."""
        if not self.batteries:
            return 0.0
            
        if self.control_strategy == 'equal_sharing':
            return sum(batt.get_max_charge_power(time_step) for batt in self.batteries)
        else:
            # For other strategies, use the sum of individual limits (may be conservative)
            return sum(batt.get_max_charge_power(time_step) for batt in self.batteries)
    
    def get_max_discharge_power(self, time_step: float) -> float:
        """Get the maximum discharge power for the system (kW)."""
        if not self.batteries:
            return 0.0
            
        if self.control_strategy == 'equal_sharing':
            return sum(batt.get_max_discharge_power(time_step) for batt in self.batteries)
        else:
            # For other strategies, use the sum of individual limits (may be conservative)
            return sum(batt.get_max_discharge_power(time_step) for batt in self.batteries)
    
    def step(self, power: float, time_step: float) -> float:
        """
        Update the battery system state based on the power flow.
        
        Args:
            power: Power to charge (>0) or discharge (<0) in kW
            time_step: Time step in hours
            
        Returns:
            Actual power charged/discharged (may be limited by constraints)
        """
        if not self.batteries:
            return 0.0
        
        if self.control_strategy == 'equal_sharing':
            return self._step_equal_sharing(power, time_step)
        elif self.control_strategy == 'priority':
            return self._step_priority(power, time_step)
        elif self.control_strategy == 'soc_balancing':
            return self._step_soc_balancing(power, time_step)
        else:
            raise ValueError(f"Unknown control strategy: {self.control_strategy}")
    
    def _step_equal_sharing(self, power: float, time_step: float) -> float:
        """Distribute power equally among all batteries."""
        n_batteries = len(self.batteries)
        if n_batteries == 0:
            return 0.0
            
        # Calculate power per battery
        power_per_batt = power / n_batteries
        total_actual_power = 0.0
        
        # Step each battery
        for batt in self.batteries:
            actual_power = batt.step(power_per_batt, time_step)
            total_actual_power += actual_power
            
        return total_actual_power
    
    def _step_priority(self, power: float, time_step: float) -> float:
        """Use batteries in order until capacity is reached."""
        remaining_power = power
        total_actual_power = 0.0
        
        for batt in self.batteries:
            if abs(remaining_power) < 1e-6:
                break
                
            # Try to use the full remaining power on this battery
            actual_power = batt.step(remaining_power, time_step)
            total_actual_power += actual_power
            
            # Update remaining power
            if power > 0:  # Charging
                remaining_power = max(0, remaining_power - actual_power)
            else:  # Discharging
                remaining_power = min(0, remaining_power - actual_power)
                
        return total_actual_power
    
    def _step_soc_balancing(self, power: float, time_step: float) -> float:
        """Distribute power to balance SOCs across batteries."""
        if not self.batteries:
            return 0.0
            
        if power > 0:  # Charging
            # Sort batteries by SOC (lowest first)
            sorted_batteries = sorted(self.batteries, key=lambda b: b.soc)
        else:  # Discharging
            # Sort batteries by SOC (highest first)
            sorted_batteries = sorted(self.batteries, key=lambda b: -b.soc)
        
        remaining_power = power
        total_actual_power = 0.0
        
        # First pass: distribute power to the most imbalanced batteries
        for batt in sorted_batteries:
            if abs(remaining_power) < 1e-6:
                break
                
            # Calculate power share based on capacity and SOC deviation from average
            avg_soc = self.get_average_soc()
            soc_deviation = abs(batt.soc - avg_soc)
            
            # Higher share for more imbalanced batteries
            power_share = remaining_power * (soc_deviation + 0.1) / (
                sum(abs(b.soc - avg_soc) + 0.1 for b in sorted_batteries) + 1e-6
            )
            
            # Step the battery
            actual_power = batt.step(power_share, time_step)
            total_actual_power += actual_power
            
            # Update remaining power
            remaining_power -= actual_power
        
        # Second pass: if there's remaining power, distribute equally
        if abs(remaining_power) > 1e-6:
            actual_power = self._step_equal_sharing(remaining_power, time_step)
            total_actual_power += actual_power
            
        return total_actual_power
    
    def reset(self, initial_soc: Optional[float] = None) -> None:
        """
        Reset all batteries in the system.
        
        Args:
            initial_soc: Optional SOC to reset all batteries to (0-1)
        """
        for batt in self.batteries:
            batt.reset(initial_soc)
    
    def get_state(self) -> Dict:
        """Get the current state of the battery system."""
        return {
            'total_capacity': self.get_total_capacity(),
            'total_energy': self.get_total_energy(),
            'average_soc': self.get_average_soc(),
            'batteries': [batt.get_state() for batt in self.batteries]
        }
