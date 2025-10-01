from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime

class BaseController(ABC):
    """
    Abstract base class for microgrid controllers.
    All controllers should inherit from this class and implement the get_action method.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the controller with any required parameters.
        
        Args:
            **kwargs: Controller-specific parameters
        """
        self.config = kwargs
    
    @abstractmethod
    def get_action(self, state: Dict[str, Any], timestamp: Optional[datetime] = None) -> Dict[str, float]:
        """
        Compute control actions based on the current state.
        
        Args:
            state: Dictionary containing the current state of the microgrid
            timestamp: Current timestamp (optional)
            
        Returns:
            Dictionary of control actions
        """
        pass
    
    def reset(self) -> None:
        """
        Reset the controller's internal state.
        This method can be overridden by subclasses if needed.
        """
        pass
    
    def update(self, **kwargs) -> None:
        """
        Update controller parameters.
        
        Args:
            **kwargs: Parameters to update
        """
        self.config.update(kwargs)
