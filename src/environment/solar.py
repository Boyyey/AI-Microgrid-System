import numpy as np
from typing import Optional, Tuple
from datetime import datetime, time

class SolarPanel:
    """
    A class representing a solar photovoltaic (PV) system.
    """
    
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
        """
        Initialize the solar PV system with the given parameters.
        
        Args:
            capacity: Nominal capacity in kW at standard test conditions (STC)
            efficiency: Panel efficiency at STC (0-1)
            temperature_coeff: Power temperature coefficient (%/°C)
            reference_temp: Reference temperature for power rating (°C)
            tilt: Panel tilt angle from horizontal (degrees)
            azimuth: Panel azimuth angle from north (degrees)
            degradation_rate: Annual degradation rate (0-1)
            soiling_loss: Loss factor due to soiling (0-1)
        """
        self.capacity = capacity
        self.efficiency = efficiency
        self.temperature_coeff = temperature_coeff
        self.reference_temp = reference_temp
        self.tilt = np.radians(tilt)
        self.azimuth = np.radians(azimuth)
        self.degradation_rate = degradation_rate
        self.soiling_loss = soiling_loss
        
        # Initialize state
        self.installation_date = datetime.now()
        self.current_efficiency = efficiency
    
    def calculate_clear_sky_irradiance(
        self,
        dt: datetime,
        latitude: float,
        longitude: float,
        altitude: float = 0.0,
    ) -> float:
        """
        Calculate clear sky solar irradiance using a simple model.
        
        Args:
            dt: Datetime for the calculation
            latitude: Location latitude in degrees
            longitude: Location longitude in degrees
            altitude: Location altitude in meters
            
        Returns:
            Global horizontal irradiance (GHI) in W/m²
        """
        # Convert to radians
        lat_rad = np.radians(latitude)
        
        # Calculate day of year and hour of day
        doy = dt.timetuple().tm_yday
        hour = dt.hour + dt.minute/60.0 + dt.second/3600.0
        
        # Solar constant (W/m²)
        solar_constant = 1367.0
        
        # Extraterrestrial radiation
        B = 2 * np.pi * (doy - 1) / 365.0
        E0 = 1.00011 + 0.034221 * np.cos(B) + 0.00128 * np.sin(B) + \
             0.000719 * np.cos(2*B) + 0.000077 * np.sin(2*B)
        
        # Solar declination (in radians)
        declination = 0.4093 * np.sin(2*np.pi * (284 + doy) / 365)
        
        # Hour angle (in radians)
        time_offset = (longitude / 15.0) * 3600  # in seconds
        solar_noon = 12.0 - (time_offset / 3600.0)
        hour_angle = np.radians(15.0 * (hour - solar_noon))
        
        # Solar zenith angle
        cos_zenith = (np.sin(lat_rad) * np.sin(declination) +
                     np.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle))
        cos_zenith = np.clip(cos_zenith, 0, 1)  # Avoid negative values at night
        
        # Air mass (Kasten-Young 1989)
        air_mass = 1.0 / (cos_zenith + 0.50572 * (96.07995 - np.degrees(np.arccos(cos_zenith)))**-1.6364)
        
        # Atmospheric transmittance (Hottel's clear sky model)
        # Simple approximation - can be replaced with more sophisticated models
        transmittance = 0.7 ** (air_mass ** 0.678)
        
        # Global horizontal irradiance (GHI)
        ghi = solar_constant * E0 * transmittance * cos_zenith
        
        return max(0, ghi)
    
    def get_panel_irradiance(
        self,
        ghi: float,
        dhi: Optional[float] = None,
        dni: Optional[float] = None,
        temp_air: float = 25.0,
    ) -> Tuple[float, float]:
        """
        Calculate the effective irradiance on the tilted panel.
        
        Args:
            ghi: Global horizontal irradiance (W/m²)
            dhi: Diffuse horizontal irradiance (W/m²), if None estimated from GHI
            dni: Direct normal irradiance (W/m²), if None estimated from GHI and DHI
            temp_air: Ambient air temperature (°C)
            
        Returns:
            Tuple of (effective_irradiance, cell_temperature)
        """
        if dhi is None:
            # Estimate DHI from GHI using Erbs model
            kt = min(ghi / 1367.0, 0.8)  # Clearness index
            if kt <= 0.22:
                dhi_ratio = 1.0 - 0.09 * kt
            elif kt <= 0.8:
                dhi_ratio = 0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4
            else:
                dhi_ratio = 0.165
            dhi = ghi * dhi_ratio
        
        if dni is None:
            # Calculate DNI from GHI and DHI
            cos_zenith = min(ghi / 1367.0, 1.0)  # Approximate cos(zenith)
            dni = (ghi - dhi) / max(0.01, cos_zenith)  # Avoid division by zero
        
        # Simple isotropic sky model for tilted surface
        # This can be replaced with more sophisticated models (Perez, Hay-Davies, etc.)
        beta = self.tilt  # Panel tilt angle
        rho = 0.2  # Ground albedo
        
        # Beam component
        beam = dni * np.cos(np.radians(90 - np.degrees(beta)))  # Simplified
        
        # Diffuse component (isotropic sky)
        diffuse = dhi * (1 + np.cos(beta)) / 2
        
        # Ground-reflected component
        ground = ghi * rho * (1 - np.cos(beta)) / 2
        
        # Total effective irradiance on the panel
        effective_irradiance = beam + diffuse + ground
        
        # Cell temperature (NOCT model)
        noct = 45.0  # Nominal Operating Cell Temperature (°C) - typical value
        temp_cell = temp_air + (noct - 20) / 0.8 * (effective_irradiance / 1000.0)
        
        return effective_irradiance, temp_cell
    
    def calculate_power(
        self,
        effective_irradiance: float,
        cell_temp: float,
        dt: Optional[datetime] = None,
    ) -> float:
        """
        Calculate the DC power output of the solar panels.
        
        Args:
            effective_irradiance: Effective irradiance on the panel (W/m²)
            cell_temp: Cell temperature (°C)
            dt: Datetime for degradation calculation
            
        Returns:
            DC power output in kW
        """
        # Apply temperature correction
        temp_delta = cell_temp - self.reference_temp
        power_temp_factor = 1 + self.temperature_coeff * temp_delta
        
        # Apply degradation if datetime is provided
        if dt is not None:
            years_operation = (dt - self.installation_date).days / 365.25
            degradation_factor = (1 - self.degradation_rate) ** years_operation
        else:
            degradation_factor = 1.0
        
        # Calculate DC power (kW)
        dc_power = (
            self.capacity * 
            (effective_irradiance / 1000.0) *  # 1000 W/m² is standard test condition
            power_temp_factor *
            degradation_factor *
            (1 - self.soiling_loss)
        )
        
        return max(0, dc_power)  # Ensure non-negative power
    
    def get_power_output(
        self,
        ghi: float,
        temp_air: float = 25.0,
        dt: Optional[datetime] = None,
        **kwargs
    ) -> float:
        """
        Calculate the power output of the solar PV system.
        
        Args:
            ghi: Global horizontal irradiance (W/m²)
            temp_air: Ambient air temperature (°C)
            dt: Datetime for degradation calculation
            **kwargs: Additional arguments passed to get_panel_irradiance
            
        Returns:
            DC power output in kW
        """
        effective_irradiance, cell_temp = self.get_panel_irradiance(
            ghi=ghi,
            temp_air=temp_air,
            **kwargs
        )
        
        return self.calculate_power(effective_irradiance, cell_temp, dt)
    
    def reset(self) -> None:
        """Reset the solar panel system to its initial state."""
        self.installation_date = datetime.now()
        self.current_efficiency = self.efficiency


class SolarFarm:
    """
    A class representing a solar farm consisting of multiple solar panels.
    Manages multiple SolarPanel instances and provides aggregate functionality.
    """
    
    def __init__(
        self,
        num_panels: int = 100,
        panel_capacity: float = 1.0,  # kW per panel
        **panel_kwargs
    ):
        """
        Initialize a solar farm with multiple solar panels.
        
        Args:
            num_panels: Number of solar panels in the farm
            panel_capacity: Capacity of each panel in kW
            **panel_kwargs: Additional arguments to pass to SolarPanel constructor
        """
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
        """
        Update the solar farm's power output based on current conditions.
        
        Args:
            dt: Current datetime
            latitude: Location latitude in degrees
            longitude: Location longitude in degrees
            temperature: Ambient temperature in °C
            cloud_cover: Fraction of sky covered by clouds (0-1)
            **kwargs: Additional arguments for individual panel updates
            
        Returns:
            Total power output in kW
        """
        self.timestamp = dt
        
        # Calculate total power output from all panels
        total_power = 0.0
        for panel in self.panels:
            # Update each panel's state and get its power output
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
        """
        Get the current available power from the solar farm.
        
        Returns:
            Available power in kW
        """
        if not hasattr(self, 'timestamp') or self.timestamp is None:
            return 0.0
            
        # Get the most recent power output from each panel
        return sum(panel.get_available_power() for panel in self.panels)
    
    def get_capacity_factor(self) -> float:
        """
        Calculate the current capacity factor of the solar farm.
        
        Returns:
            Capacity factor (0-1)
        """
        if self.total_capacity == 0:
            return 0.0
        return self.get_available_power() / self.total_capacity
    
    def get_efficiency(self) -> float:
        """
        Calculate the average efficiency of all panels in the farm.
        
        Returns:
            Average panel efficiency (0-1)
        """
        if not self.panels:
            return 0.0
        return sum(panel.efficiency for panel in self.panels) / len(self.panels)
    
    def add_panels(self, num_panels: int, **panel_kwargs) -> None:
        """
        Add more panels to the solar farm.
        
        Args:
            num_panels: Number of panels to add
            **panel_kwargs: Arguments for the new panels
        """
        if num_panels <= 0:
            return
            
        new_panels = [SolarPanel(**panel_kwargs) for _ in range(num_panels)]
        self.panels.extend(new_panels)
        self.num_panels += num_panels
        self.total_capacity += num_panels * panel_kwargs.get('capacity', 1.0)
    
    def remove_panels(self, num_panels: int) -> None:
        """
        Remove panels from the solar farm.
        
        Args:
            num_panels: Number of panels to remove
        """
        if num_panels <= 0:
            return
            
        if num_panels >= self.num_panels:
            # Remove all panels
            removed_capacity = sum(p.capacity for p in self.panels)
            self.panels = []
            self.num_panels = 0
        else:
            # Remove the specified number of panels (oldest first)
            removed_capacity = sum(p.capacity for p in self.panels[:num_panels])
            self.panels = self.panels[num_panels:]
            self.num_panels -= num_panels
            
        self.total_capacity = max(0, self.total_capacity - removed_capacity)
    
    def reset(self) -> None:
        """Reset all panels in the solar farm to their initial state."""
        for panel in self.panels:
            panel.reset()
        self.timestamp = None
