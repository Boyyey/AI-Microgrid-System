"""
Grid module for the microgrid simulation.
Handles the connection between the microgrid and the main power grid.
"""

class Grid:
    """Represents the main power grid connection."""
    
    def __init__(
        self,
        max_import_power: float = 1000.0,  # kW
        max_export_power: float = 1000.0,  # kW
        import_price: float = 0.15,  # $/kWh
        export_price: float = 0.10,  # $/kWh
    ):
        """
        Initialize the grid connection.
        
        Args:
            max_import_power: Maximum power that can be imported from the grid (kW)
            max_export_power: Maximum power that can be exported to the grid (kW)
            import_price: Price for importing power from the grid ($/kWh)
            export_price: Price for exporting power to the grid ($/kWh)
        """
        self.max_import_power = max_import_power
        self.max_export_power = max_export_power
        self.import_price = import_price
        self.export_price = export_price
        self.imported_energy = 0.0  # kWh
        self.exported_energy = 0.0  # kWh
        self.current_import = 0.0  # kW
        self.current_export = 0.0  # kW
    
    def set_power_flow(self, net_power: float) -> float:
        """
        Set the power flow between the microgrid and the main grid.
        
        Args:
            net_power: Positive for importing from grid, negative for exporting to grid (kW)
            
        Returns:
            Actual power flow (kW), considering grid constraints
        """
        if net_power > 0:
            # Importing from grid
            self.current_import = min(net_power, self.max_import_power)
            self.current_export = 0.0
            return self.current_import
        else:
            # Exporting to grid
            self.current_export = min(-net_power, self.max_export_power)
            self.current_import = 0.0
            return -self.current_export
    
    def update(self, time_elapsed: float) -> None:
        """
        Update the energy counters based on the current power flow.
        
        Args:
            time_elapsed: Time elapsed since last update (hours)
        """
        self.imported_energy += self.current_import * time_elapsed
        self.exported_energy += self.current_export * time_elapsed
    
    def get_import_cost(self) -> float:
        """Calculate the total cost of imported energy."""
        return self.imported_energy * self.import_price
    
    def get_export_revenue(self) -> float:
        """Calculate the total revenue from exported energy."""
        return self.exported_energy * self.export_price
    
    def reset(self) -> None:
        """Reset the grid connection to its initial state."""
        self.imported_energy = 0.0
        self.exported_energy = 0.0
        self.current_import = 0.0
        self.current_export = 0.0
