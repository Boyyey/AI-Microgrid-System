import numpy as np
from typing import Optional, Tuple, List
from datetime import datetime, time

class SolarPanel:
    """A class representing a solar photovoltaic (PV) system."""
    
    def __init__(
        self,
        capacity: float = 100.0,  # kW
        efficiency: float = 0.18,  # Panel efficiency (0-1)
        temperature_coeff: float = -0.004,  # %/°C
        reference_temp: float = 25.0,  # °C
        tilt: float = 30.0,  # degrees from horizontal
        azimuth: float = 180.0,  # degrees from north (180 = south-facing)
        degradation_rate: float = 0.005,  # Annual degradation rate (0-1)
        soiling_loss: float = 0.02,  # Soiling loss factor (0-1)
    ):
        self.capacity = capacity
        self.efficiency = efficiency
        self.temperature_coeff = temperature_coeff
        self.reference_temp = reference_temp
        self.tilt = np.radians(tilt)
        self.azimuth = np.radians(azimuth)
        self.degradation_rate = degradation_rate
        self.soiling_loss = soiling_loss
        self.installation_date = datetime.now()
        self.current_efficiency = efficiency
        self.last_power_output = 0.0

    def calculate_clear_sky_irradiance(
        self,
        dt: datetime,
        latitude: float,
        longitude: float,
        altitude: float = 0.0,
    ) -> float:
        # [Previous implementation remains the same]
        return 0.0  # Placeholder

    def calculate_power(
        self,
        irradiance: float,
        cell_temp: float,
        dt: datetime,
    ) -> float:
        # [Previous implementation remains the same]
        return 0.0  # Placeholder

    def update_irradiance(
        self,
        dt: datetime,
        latitude: float,
        longitude: float,
        temperature: float = 25.0,
        cloud_cover: float = 0.0,
        **kwargs
    ) -> float:
        # [Previous implementation remains the same]
        return 0.0  # Placeholder

    def get_available_power(self) -> float:
        return self.last_power_output

    def reset(self) -> None:
        self.installation_date = datetime.now()
        self.current_efficiency = self.efficiency
        self.last_power_output = 0.0


class SolarFarm:
    """A class representing a solar farm with multiple solar panels."""
    
    def __init__(
        self,
        num_panels: int = 100,
        panel_capacity: float = 1.0,  # kW per panel
        **panel_kwargs
    ):
        self.num_panels = num_panels
        self.panels = [
            SolarPanel(capacity=panel_capacity, **panel_kwargs)
            for _ in range(num_panels)
        ]
        self.total_capacity = num_panels * panel_capacity
        self.timestamp = None
    
    def update_irradiance(
        self,
        dt: datetime,
        latitude: float,
        longitude: float,
        temperature: float = 25.0,
        cloud_cover: float = 0.0,
        **kwargs
    ) -> float:
        self.timestamp = dt
        total_power = 0.0
        
        for panel in self.panels:
            power = panel.update_irradiance(
                dt=dt,
                latitude=latitude,
                longitude=longitude,
                temperature=temperature,
                cloud_cover=cloud_cover,
                **kwargs
            )
            total_power += power
            
        return total_power
    
    def get_available_power(self) -> float:
        if not hasattr(self, 'timestamp') or self.timestamp is None:
            return 0.0
        return sum(panel.get_available_power() for panel in self.panels)
    
    def get_capacity_factor(self) -> float:
        if self.total_capacity == 0:
            return 0.0
        return self.get_available_power() / self.total_capacity
    
    def get_efficiency(self) -> float:
        if not self.panels:
            return 0.0
        return sum(panel.efficiency for panel in self.panels) / len(self.panels)
    
    def add_panels(self, num_panels: int, **panel_kwargs) -> None:
        if num_panels <= 0:
            return
        
        new_panels = [SolarPanel(**panel_kwargs) for _ in range(num_panels)]
        self.panels.extend(new_panels)
        self.num_panels += num_panels
        self.total_capacity += num_panels * panel_kwargs.get('capacity', 1.0)
    
    def remove_panels(self, num_panels: int) -> None:
        if num_panels <= 0:
            return
        
        if num_panels >= self.num_panels:
            removed_capacity = sum(p.capacity for p in self.panels)
            self.panels = []
            self.num_panels = 0
        else:
            removed_capacity = sum(p.capacity for p in self.panels[:num_panels])
            self.panels = self.panels[num_panels:]
            self.num_panels -= num_panels
        
        self.total_capacity = max(0, self.total_capacity - removed_capacity)
    
    def reset(self) -> None:
        for panel in self.panels:
            panel.reset()
        self.timestamp = None
