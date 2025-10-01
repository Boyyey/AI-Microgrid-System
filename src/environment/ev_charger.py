import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, time, timedelta
import random

class EVCharger:
    """
    A class representing an electric vehicle charger.
    """
    
    def __init__(
        self,
        max_power: float = 22.0,  # kW
        efficiency: float = 0.95,  # Charging efficiency (0-1)
        voltage: float = 400.0,  # V
        phases: int = 3,  # Number of phases
        connector_type: str = 'Type 2',  # Connector type
        name: str = 'ev_charger'
    ):
        """
        Initialize the EV charger.
        
        Args:
            max_power: Maximum charging power in kW
            efficiency: Charging efficiency (0-1)
            voltage: Operating voltage in V
            phases: Number of phases (1 or 3)
            connector_type: Type of connector (e.g., 'Type 1', 'Type 2', 'CCS', 'CHAdeMO')
            name: Name or identifier for the charger
        """
        self.max_power = max_power
        self.efficiency = efficiency
        self.voltage = voltage
        self.phases = phases
        self.connector_type = connector_type
        self.name = name
        
        # State
        self.connected_vehicle = None
        self.current_power = 0.0
        self.energy_delivered = 0.0  # kWh
        self.charging_sessions = []
    
    def connect_vehicle(
        self,
        battery_capacity: float,  # kWh
        current_soc: float,  # 0-1
        target_soc: float = 0.9,  # 0-1
        max_charge_rate: Optional[float] = None,  # kW
        departure_time: Optional[datetime] = None,
        arrival_time: Optional[datetime] = None
    ) -> bool:
        """
        Connect an electric vehicle to the charger.
        
        Args:
            battery_capacity: Vehicle battery capacity in kWh
            current_soc: Current state of charge (0-1)
            target_soc: Target state of charge (0-1)
            max_charge_rate: Maximum charge rate in kW (None for vehicle limit)
            departure_time: Expected departure time
            arrival_time: Vehicle arrival time (defaults to now)
            
        Returns:
            True if connection successful, False otherwise
        """
        if self.connected_vehicle is not None:
            return False  # Charger already in use
            
        if arrival_time is None:
            arrival_time = datetime.now()
            
        if departure_time is not None and departure_time <= arrival_time:
            return False  # Invalid departure time
            
        self.connected_vehicle = {
            'battery_capacity': battery_capacity,
            'current_soc': current_soc,
            'target_soc': target_soc,
            'max_charge_rate': min(max_charge_rate, self.max_power) if max_charge_rate is not None else self.max_power,
            'arrival_time': arrival_time,
            'departure_time': departure_time,
            'energy_delivered': 0.0,
            'charging_started': False,
            'fully_charged': False
        }
        return True
    
    def disconnect_vehicle(self) -> Optional[Dict]:
        """
        Disconnect the connected vehicle.
        
        Returns:
            Dict with charging session details, or None if no vehicle was connected
        """
        if self.connected_vehicle is None:
            return None
            
        session = {
            'start_time': self.connected_vehicle.get('start_time'),
            'end_time': datetime.now(),
            'energy_delivered': self.connected_vehicle['energy_delivered'],
            'initial_soc': self.connected_vehicle.get('current_soc', 0),
            'final_soc': self.connected_vehicle.get('current_soc', 0),
            'target_soc': self.connected_vehicle.get('target_soc', 0.9),
            'battery_capacity': self.connected_vehicle.get('battery_capacity', 0)
        }
        
        self.charging_sessions.append(session)
        self.connected_vehicle = None
        self.current_power = 0.0
        
        return session
    
    def step(self, time_step: float, available_power: Optional[float] = None) -> Dict:
        """
        Update the charger state for the given time step.
        
        Args:
            time_step: Time step in hours
            available_power: Available power from the grid in kW (None for unlimited)
            
        Returns:
            Dict with charging status and metrics
        """
        if self.connected_vehicle is None:
            self.current_power = 0.0
            return {
                'power': 0.0,
                'energy': 0.0,
                'current_soc': 0.0,
                'status': 'idle',
                'fully_charged': False
            }
        
        # Initialize start time if this is the first step
        if not self.connected_vehicle['charging_started']:
            self.connected_vehicle['start_time'] = datetime.now()
            self.connected_vehicle['charging_started'] = True
        
        # Check if vehicle is already fully charged
        if self.connected_vehicle['fully_charged']:
            self.current_power = 0.0
            return {
                'power': 0.0,
                'energy': 0.0,
                'current_soc': self.connected_vehicle['current_soc'],
                'status': 'fully_charged',
                'fully_charged': True
            }
        
        # Calculate maximum possible charge power
        max_charge_power = min(
            self.max_power,
            self.connected_vehicle['max_charge_rate']
        )
        
        # Apply available power limit if provided
        if available_power is not None:
            max_charge_power = min(max_charge_power, available_power)
        
        # Calculate energy to add
        energy_to_add = max_charge_power * time_step * self.efficiency
        
        # Calculate maximum energy that can be added to reach target SOC
        max_energy_to_target = (
            (self.connected_vehicle['target_soc'] - self.connected_vehicle['current_soc']) *
            self.connected_vehicle['battery_capacity']
        )
        
        # Limit energy to add based on target SOC
        energy_to_add = min(energy_to_add, max_energy_to_target)
        
        # Update vehicle state
        self.connected_vehicle['current_soc'] += energy_to_add / self.connected_vehicle['battery_capacity']
        self.connected_vehicle['energy_delivered'] += energy_to_add
        
        # Check if target SOC is reached
        if self.connected_vehicle['current_soc'] >= self.connected_vehicle['target_soc'] - 1e-6:
            self.connected_vehicle['current_soc'] = min(self.connected_vehicle['current_soc'], 1.0)
            self.connected_vehicle['fully_charged'] = True
            self.current_power = 0.0
            status = 'fully_charged'
        else:
            self.current_power = energy_to_add / (time_step * self.efficiency + 1e-6)
            status = 'charging'
        
        # Update energy delivered
        self.energy_delivered += energy_to_add
        
        return {
            'power': self.current_power,
            'energy': energy_to_add,
            'current_soc': self.connected_vehicle['current_soc'],
            'status': status,
            'fully_charged': self.connected_vehicle['fully_charged']
        }
    
    def get_charging_profile(
        self,
        time_horizon: float = 24.0,  # hours
        time_step: float = 0.25,  # hours
        available_power: Optional[float] = None
    ) -> List[Dict]:
        """
        Simulate the charging profile for the connected vehicle.
        
        Args:
            time_horizon: Total time to simulate in hours
            time_step: Time step for simulation in hours
            available_power: Available power from the grid in kW (None for unlimited)
            
        Returns:
            List of dicts with charging profile data
        """
        if self.connected_vehicle is None:
            return []
        
        # Save current state
        original_state = {
            'current_soc': self.connected_vehicle['current_soc'],
            'energy_delivered': self.connected_vehicle['energy_delivered'],
            'fully_charged': self.connected_vehicle['fully_charged']
        }
        
        profile = []
        time_elapsed = 0.0
        
        while time_elapsed < time_horizon and not self.connected_vehicle['fully_charged']:
            # Simulate one time step
            result = self.step(time_step, available_power)
            
            profile.append({
                'time': time_elapsed,
                'power': result['power'],
                'energy': result['energy'],
                'soc': result['current_soc'],
                'status': result['status']
            })
            
            time_elapsed += time_step
            
            # Stop if fully charged
            if result['fully_charged']:
                break
        
        # Restore original state
        if self.connected_vehicle is not None:
            self.connected_vehicle.update(original_state)
        
        return profile
    
    def get_status(self) -> Dict:
        """Get the current status of the charger."""
        if self.connected_vehicle is None:
            return {
                'status': 'available',
                'power': 0.0,
                'connected_vehicle': None
            }
        
        return {
            'status': 'fully_charged' if self.connected_vehicle['fully_charged'] else 'charging',
            'power': self.current_power,
            'connected_vehicle': {
                'battery_capacity': self.connected_vehicle['battery_capacity'],
                'current_soc': self.connected_vehicle['current_soc'],
                'target_soc': self.connected_vehicle['target_soc'],
                'energy_delivered': self.connected_vehicle['energy_delivered'],
                'charging_started': self.connected_vehicle['charging_started']
            }
        }


class EVFleet:
    """
    A class representing a fleet of electric vehicles and their charging infrastructure.
    """
    
    def __init__(
        self,
        num_chargers: int = 10,
        charger_power: float = 22.0,  # kW
        arrival_distribution: str = 'normal',  # 'normal', 'uniform', 'poisson'
        departure_distribution: str = 'normal',  # 'normal', 'uniform', 'poisson'
        battery_capacity_dist: Tuple[float, float] = (40.0, 100.0),  # kWh (min, max)
        initial_soc_dist: Tuple[float, float] = (0.2, 0.5),  # 0-1 (min, max)
        target_soc_dist: Tuple[float, float] = (0.8, 1.0),  # 0-1 (min, max)
        seed: Optional[int] = None
    ):
        """
        Initialize the EV fleet.
        
        Args:
            num_chargers: Number of charging stations
            charger_power: Power rating of each charger in kW
            arrival_distribution: Distribution for arrival times ('normal', 'uniform', 'poisson')
            departure_distribution: Distribution for departure times ('normal', 'uniform', 'poisson')
            battery_capacity_dist: Tuple of (min, max) battery capacity in kWh
            initial_soc_dist: Tuple of (min, max) initial state of charge (0-1)
            target_soc_dist: Tuple of (min, max) target state of charge (0-1)
            seed: Random seed for reproducibility
        """
        self.chargers = [EVCharger(max_power=charger_power, name=f'charger_{i}') 
                        for i in range(num_chargers)]
        
        self.arrival_distribution = arrival_distribution
        self.departure_distribution = departure_distribution
        self.battery_capacity_dist = battery_capacity_dist
        self.initial_soc_dist = initial_soc_dist
        self.target_soc_dist = target_soc_dist
        
        # Initialize random number generator
        self.rng = random.Random(seed) if seed is not None else random
        
        # Statistics
        self.total_energy_delivered = 0.0
        self.total_charging_sessions = 0
        self.peak_power_demand = 0.0
    
    def generate_vehicle_arrival(self) -> Dict:
        """
        Generate a random vehicle arrival.
        
        Returns:
            Dict with vehicle parameters
        """
        # Generate random battery capacity
        battery_capacity = self.rng.uniform(*self.battery_capacity_dist)
        
        # Generate random initial and target SOC
        initial_soc = self.rng.uniform(*self.initial_soc_dist)
        target_soc = min(1.0, self.rng.uniform(*self.target_soc_dist))
        
        # Generate arrival and departure times
        if self.arrival_distribution == 'normal':
            # Peak around 8 AM and 6 PM
            hour = (self.rng.normal(8, 2) % 24 + self.rng.normal(20, 2) % 24) / 2
            hour = max(0, min(23, hour))
        elif self.arrival_distribution == 'poisson':
            # More arrivals in the morning and evening
            hour = self.rng.expovariate(0.2) % 24
        else:  # uniform
            hour = self.rng.uniform(0, 24)
        
        arrival_time = datetime.now().replace(
            hour=int(hour),
            minute=int((hour % 1) * 60),
            second=0,
            microsecond=0
        )
        
        # Generate parking duration (hours)
        if self.departure_distribution == 'normal':
            duration = max(0.5, min(24, self.rng.normal(4, 2)))
        elif self.departure_distribution == 'poisson':
            duration = max(0.5, min(24, self.rng.expovariate(0.2)))
        else:  # uniform
            duration = self.rng.uniform(0.5, 24)
        
        departure_time = arrival_time + timedelta(hours=duration)
        
        return {
            'battery_capacity': battery_capacity,
            'initial_soc': initial_soc,
            'target_soc': target_soc,
            'arrival_time': arrival_time,
            'departure_time': departure_time,
            'max_charge_rate': self.chargers[0].max_power  # All chargers have same power rating
        }
    
    def connect_vehicle(self, vehicle: Optional[Dict] = None) -> bool:
        """
        Connect a vehicle to an available charger.
        
        Args:
            vehicle: Vehicle parameters (if None, a random vehicle is generated)
            
        Returns:
            True if connected successfully, False otherwise
        """
        if vehicle is None:
            vehicle = self.generate_vehicle_arrival()
        
        # Find an available charger
        for charger in self.chargers:
            if charger.connected_vehicle is None:
                return charger.connect_vehicle(
                    battery_capacity=vehicle['battery_capacity'],
                    current_soc=vehicle['initial_soc'],
                    target_soc=vehicle['target_soc'],
                    max_charge_rate=vehicle['max_charge_rate'],
                    arrival_time=vehicle['arrival_time'],
                    departure_time=vehicle['departure_time']
                )
        
        return False  # No available chargers
    
    def disconnect_vehicle(self, charger_index: int) -> Optional[Dict]:
        """
        Disconnect a vehicle from a charger.
        
        Args:
            charger_index: Index of the charger
            
        Returns:
            Charging session details or None if no vehicle was connected
        """
        if 0 <= charger_index < len(self.chargers):
            return self.chargers[charger_index].disconnect_vehicle()
        return None
    
    def step(self, time_step: float, available_power: Optional[float] = None) -> Dict:
        """
        Update the state of all chargers in the fleet.
        
        Args:
            time_step: Time step in hours
            available_power: Total available power in kW (None for unlimited)
            
        Returns:
            Dict with fleet status and metrics
        """
        total_power = 0.0
        total_energy = 0.0
        num_charging = 0
        num_available = 0
        num_fully_charged = 0
        
        # If available_power is provided, distribute it among chargers
        if available_power is not None:
            # Simple equal sharing for now
            power_per_charger = available_power / len(self.chargers)
        else:
            power_per_charger = None
        
        # Update each charger
        for charger in self.chargers:
            result = charger.step(time_step, power_per_charger)
            
            total_power += result['power']
            total_energy += result['energy']
            
            if result['status'] == 'charging':
                num_charging += 1
            elif result['status'] == 'fully_charged':
                num_fully_charged += 1
            else:
                num_available += 1
        
        # Update statistics
        self.total_energy_delivered += total_energy
        self.peak_power_demand = max(self.peak_power_demand, total_power)
        
        return {
            'total_power': total_power,
            'total_energy': total_energy,
            'num_charging': num_charging,
            'num_available': num_available,
            'num_fully_charged': num_fully_charged,
            'utilization': (num_charging + num_fully_charged) / len(self.chargers) if self.chargers else 0.0
        }
    
    def get_total_charging_power(self) -> float:
        """
        Calculate the total power being used by all chargers in the fleet.
        
        Returns:
            Total charging power in kW
        """
        return sum(c.current_power for c in self.chargers if c.connected_vehicle is not None)
    
    def get_status(self) -> Dict:
        """Get the current status of the EV fleet."""
        # Initialize status dictionary
        status = {
            'num_chargers': len(self.chargers),
            'available_chargers': 0,
            'total_energy_delivered': self.total_energy_delivered,
            'total_charging_sessions': self.total_charging_sessions,
            'peak_power_demand': self.peak_power_demand,
            'current_total_power': self.get_total_charging_power(),
            'num_charging': 0,
            'num_fully_charged': 0,
            'chargers': []
        }
        
        # Update status based on each charger's state
        for charger in self.chargers:
            charger_status = charger.get_status()
            status['chargers'].append(charger_status)
            
            if charger_status['status'] == 'available':
                status['available_chargers'] += 1
            elif charger_status['status'] == 'charging':
                status['num_charging'] += 1
            elif charger_status['status'] == 'fully_charged':
                status['num_fully_charged'] += 1
        
        return status
    
    def reset(self) -> None:
        """Reset the EV fleet to its initial state."""
        for charger in self.chargers:
            if charger.connected_vehicle is not None:
                charger.disconnect_vehicle()
        
        self.total_energy_delivered = 0.0
        self.total_charging_sessions = 0
        self.peak_power_demand = 0.0
