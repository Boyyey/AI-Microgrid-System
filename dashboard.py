import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import os
import sys

# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.environment.microgrid import Microgrid
from src.environment.battery import Battery
from src.controllers.rule_based_controller import RuleBasedController, GreedyController
from src.controllers.rl_controller import RLController, MicrogridEnv

# Page configuration
st.set_page_config(
    page_title="AI Microgrid Simulator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    .metric-card {
        background-color: #0e1117;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
        color: #4CAF50;
    }
    .metric-label {
        font-size: 14px;
        color: #9e9e9e;
    }
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
</style>
""", unsafe_allow_html=True)

class MicrogridDashboard:
    """Dashboard for the AI Microgrid Simulator."""
    
    def __init__(self):
        """Initialize the dashboard."""
        self.microgrid = None
        self.controller = None
        self.simulation_data = []
        self.simulation_running = False
        self.current_step = 0
        self.max_steps = 24 * 7  # One week of hourly steps
        self.simulation_speed = st.sidebar.slider("Simulation Speed", 1, 10, 1)
        
        # Initialize session state
        if 'simulation_data' not in st.session_state:
            st.session_state.simulation_data = []
        if 'simulation_running' not in st.session_state:
            st.session_state.simulation_running = False
        if 'current_step' not in st.session_state:
            st.session_state.current_step = 0
        
        # Set up the sidebar
        self.setup_sidebar()
        
        # Initialize the microgrid and controller
        self.initialize_system()
    
    def setup_sidebar(self):
        """Set up the sidebar controls."""
        st.sidebar.title("⚡ AI Microgrid Simulator")
        
        # System Configuration
        st.sidebar.header("System Configuration")
        
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            self.solar_capacity = st.number_input(
                "Solar Capacity (kW)", 
                min_value=1.0, 
                max_value=1000.0, 
                value=100.0, 
                step=10.0
            )
            
            self.battery_capacity = st.number_input(
                "Battery Capacity (kWh)", 
                min_value=1.0, 
                max_value=2000.0, 
                value=200.0, 
                step=10.0
            )
            
        with col2:
            self.battery_soc = st.slider(
                "Initial Battery SOC (%)", 
                min_value=0, 
                max_value=100, 
                value=50, 
                step=5
            ) / 100.0
            
            self.max_grid_power = st.number_input(
                "Max Grid Power (kW)", 
                min_value=10.0, 
                max_value=500.0, 
                value=100.0, 
                step=10.0
            )
        
        # Load Configuration
        st.sidebar.header("Load Configuration")
        
        self.load_types = {
            "Residential": {"base_power": 5.0, "variation": 0.5},
            "Commercial": {"base_power": 20.0, "variation": 0.7},
            "Industrial": {"base_power": 50.0, "variation": 0.3},
            "Critical": {"base_power": 10.0, "variation": 0.1}
        }
        
        self.loads = {}
        for load_type, params in self.load_types.items():
            count = st.sidebar.number_input(
                f"Number of {load_type} Loads", 
                min_value=0, 
                max_value=20, 
                value=2 if load_type == "Residential" else 1 if load_type == "Commercial" else 0,
                step=1
            )
            if count > 0:
                self.loads[load_type] = {
                    "count": count,
                    "base_power": params["base_power"],
                    "variation": params["variation"]
                }
        
        # Controller Selection
        st.sidebar.header("Controller")
        
        self.controller_type = st.sidebar.selectbox(
            "Controller Type",
            ["Rule-Based", "Greedy", "Reinforcement Learning"],
            index=0
        )
        
        # Simulation Controls
        st.sidebar.header("Simulation Controls")
        
        if st.sidebar.button("🔄 Reset Simulation"):
            self.reset_simulation()
        
        if st.sidebar.button("▶️ Start Simulation"):
            self.start_simulation()
        
        if st.sidebar.button("⏸️ Pause Simulation"):
            self.pause_simulation()
        
        # Add a download button for simulation data
        if st.sidebar.button("💾 Export Data"):
            self.export_data()
        
        # Add a section for RL model management if RL controller is selected
        if self.controller_type == "Reinforcement Learning":
            self.setup_rl_controls()
    
    def setup_rl_controls(self):
        """Set up RL-specific controls."""
        st.sidebar.header("RL Model")
        
        # Model selection
        model_options = ["PPO", "SAC", "TD3"]
        self.rl_algorithm = st.sidebar.selectbox("Algorithm", model_options, index=0)
        
        # Training parameters
        if st.sidebar.checkbox("Show Training Options"):
            self.training_steps = st.sidebar.number_input(
                "Training Steps", 
                min_value=1000, 
                max_value=1000000, 
                value=10000, 
                step=1000
            )
            
            if st.sidebar.button("🎓 Train Model"):
                self.train_rl_model()
        
        # Model loading/saving
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            if st.button("💾 Save Model"):
                self.save_rl_model()
        
        with col2:
            self.model_file = st.file_uploader("Load Model", type=["zip"])
            if self.model_file is not None:
                self.load_rl_model()
    
    def initialize_system(self):
        """Initialize the microgrid and controller."""
        # Import MicrogridConfig here to avoid circular imports
        from src.environment.microgrid import MicrogridConfig, ControlMode
        
        # Create configuration object
        config = MicrogridConfig(
            solar_capacity=self.solar_capacity,
            battery_capacity=self.battery_capacity,
            initial_soc=self.battery_soc,
            max_grid_power=self.max_grid_power,
            num_ev_chargers=2,  # Default value, can be made configurable
            time_step=1.0,  # 1 hour time step
            control_mode=ControlMode.ECONOMIC
        )
        
        # Create microgrid with configuration
        self.microgrid = Microgrid(config=config)
        
        # Add loads with the new interface
        for load_type, params in self.loads.items():
            for i in range(params["count"]):
                load_name = f"{load_type}_{i+1}"
                # Set higher priority for critical loads
                priority = 1 if load_type == "Critical" else 3
                self.microgrid.add_load(
                    name=load_name,
                    profile=params["base_power"],
                    is_controllable=(load_type != "Critical"),
                    priority=priority
                )
        
        # Create controller
        if self.controller_type == "Rule-Based":
            self.controller = RuleBasedController()
        elif self.controller_type == "Greedy":
            self.controller = GreedyController()
        elif self.controller_type == "Reinforcement Learning":
            self.controller = RLController(model_class=self.rl_algorithm)
    
    def reset_simulation(self):
        """Reset the simulation to its initial state."""
        st.session_state.simulation_data = []
        st.session_state.current_step = 0
        st.session_state.simulation_running = False
        self.initialize_system()
        st.experimental_rerun()
    
    def start_simulation(self):
        """Start or resume the simulation."""
        st.session_state.simulation_running = True
    
    def pause_simulation(self):
        """Pause the simulation."""
        st.session_state.simulation_running = False
    
    def train_rl_model(self):
        """Train the RL model."""
        if self.controller_type != "Reinforcement Learning":
            st.sidebar.warning("RL training is only available for the Reinforcement Learning controller.")
            return
        
        # Create a progress bar
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        # Create a simple environment for training
        env = MicrogridEnv(
            microgrid=self.microgrid,
            episode_length=24 * 7  # One week per episode
        )
        
        # Wrap in DummyVecEnv for compatibility
        env = DummyVecEnv([lambda: env])
        
        # Initialize the RL controller
        self.controller = RLController(model_class=self.rl_algorithm)
        
        # Train the model
        try:
            self.controller.train(
                env=env,
                total_timesteps=self.training_steps,
                log_dir="./logs"
            )
            st.sidebar.success("Training completed successfully!")
        except Exception as e:
            st.sidebar.error(f"Training failed: {str(e)}")
        finally:
            progress_bar.empty()
            status_text.empty()
    
    def save_rl_model(self):
        """Save the trained RL model."""
        if self.controller is None or not hasattr(self.controller, 'save'):
            st.sidebar.warning("No trained model to save.")
            return
        
        try:
            model_path = f"./models/{self.rl_algorithm.lower()}_microgrid"
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.controller.save(model_path)
            st.sidebar.success(f"Model saved to {model_path}.zip")
        except Exception as e:
            st.sidebar.error(f"Failed to save model: {str(e)}")
    
    def load_rl_model(self):
        """Load a trained RL model."""
        if self.model_file is None:
            return
        
        try:
            # Save the uploaded file temporarily
            temp_path = "./temp_model.zip"
            with open(temp_path, "wb") as f:
                f.write(self.model_file.getvalue())
            
            # Load the model
            self.controller = RLController(
                model_path=temp_path,
                model_class=self.rl_algorithm
            )
            
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            st.sidebar.success("Model loaded successfully!")
        except Exception as e:
            st.sidebar.error(f"Failed to load model: {str(e)}")
    
    def export_data(self):
        """Export simulation data to a CSV file."""
        if not st.session_state.simulation_data:
            st.sidebar.warning("No simulation data to export.")
            return
        
        try:
            df = pd.DataFrame(st.session_state.simulation_data)
            csv = df.to_csv(index=False)
            
            # Create a download button
            st.sidebar.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name="microgrid_simulation.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.sidebar.error(f"Failed to export data: {str(e)}")
    
    def run_simulation_step(self):
        """Run a single simulation step."""
        if not st.session_state.simulation_running:
            return
        
        # Get current datetime (simulated)
        current_dt = datetime(2023, 1, 1) + timedelta(hours=st.session_state.current_step)
        
        # Update solar generation based on time of day
        hour = current_dt.hour
        solar_irradiance = max(0, 800 * np.sin(np.pi * (hour - 6) / 12)) if 6 <= hour <= 18 else 0
        self.microgrid.update_solar_generation(solar_irradiance)
        
        # Update wind generation (simple model with some randomness)
        wind_speed = 5 + 5 * np.sin(2 * np.pi * st.session_state.current_step / 24) + np.random.normal(0, 1)
        self.microgrid.update_wind_generation(wind_speed)
        
        # Update EV fleet (this will update the charging load)
        ev_load = self.microgrid.update_ev_fleet(current_dt)
        
        # Get current state for the controller
        state = self.microgrid.get_current_state()
        
        # Add additional state information
        state.update({
            'hour_of_day': hour,
            'day_of_week': current_dt.weekday(),
            'price': 0.15 if 7 <= hour < 21 else 0.08  # Simple time-of-use pricing
        })
        
        # Get control action
        action = self.controller.get_action(state, current_dt)
        
        # Step the simulation
        metrics = self.microgrid.step(action, current_dt)
        
        # Add to simulation data
        data_point = {
            'timestamp': current_dt,
            'solar_generation': metrics.get('solar_generation', 0),
            'wind_generation': metrics.get('wind_generation', 0),
            'total_generation': metrics.get('total_generation', 0),
            'base_load': metrics.get('base_load', 0),
            'ev_load': metrics.get('ev_load', 0),
            'total_load': metrics.get('total_load', 0),
            'battery_soc': metrics.get('battery_soc', 0.5),
            'battery_power': metrics.get('battery_power', 0),
            'grid_import': metrics.get('grid_import', 0),
            'grid_export': metrics.get('grid_export', 0),
            'unmet_demand': metrics.get('unmet_demand', 0),
            'controller_type': self.controller_type
        }
        
        st.session_state.simulation_data.append(data_point)
        st.session_state.current_step += 1
        
        # Pause if we've reached the maximum number of steps
        if st.session_state.current_step >= self.max_steps:
            st.session_state.simulation_running = False
    
    def render_dashboard(self):
        """Render the main dashboard."""
        st.title("AI Microgrid Simulator")
        
        # Run simulation step if needed
        if st.session_state.simulation_running:
            self.run_simulation_step()
            time.sleep(1.0 / self.simulation_speed)
            st.experimental_rerun()
        
        # Display metrics
        self.render_metrics()
        
        # Display charts
        self.render_charts()
        
        # Display simulation controls
        self.render_controls()
    
    def render_metrics(self):
        """Render the metrics section."""
        if not st.session_state.simulation_data:
            return
        
        # Get the latest data point
        latest = st.session_state.simulation_data[-1]
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Solar Generation", f"{latest['solar_generation']:.1f} kW")
        
        with col2:
            st.metric("Load Demand", f"{latest['load_demand']:.1f} kW")
        
        with col3:
            st.metric("Battery SOC", f"{latest['battery_soc']*100:.1f}%")
        
        with col4:
            net_grid = latest['grid_import'] - latest['grid_export']
            if net_grid > 0:
                st.metric("Grid Import", f"{net_grid:.1f} kW")
            else:
                st.metric("Grid Export", f"{-net_grid:.1f} kW")
    
    def render_charts(self):
        """Render the data visualization charts with enhanced metrics."""
        if not st.session_state.simulation_data:
            st.warning("No simulation data available. Start the simulation to see results.")
            return
        
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(st.session_state.simulation_data)
        
        # Create tabs for different visualizations
        tab1, tab2, tab3 = st.tabs(["Power Flow", "Energy Sources & Loads", "Battery & Grid"])
        
        with tab1:
            # Main power flow chart with multiple y-axes
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            
            # Add generation traces
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['solar_generation'], 
                         name="Solar Generation", line=dict(color='gold')),
                secondary_y=False,
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['wind_generation'],
                         name="Wind Generation", line=dict(color='lightblue')),
                secondary_y=False,
            )
            
            # Add load traces
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['base_load'], 
                         name="Base Load", line=dict(color='red')),
                secondary_y=False,
            )
            
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['ev_load'],
                         name="EV Charging Load", line=dict(color='purple')),
                secondary_y=False,
            )
            
            # Add battery power (positive for discharge, negative for charge)
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['battery_power'],
                         name="Battery Power", line=dict(color='green')),
                secondary_y=False,
            )
            
            # Add battery SOC on secondary y-axis
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['battery_soc']*100, 
                         name="Battery SOC (%)", line=dict(color='darkgreen', dash='dash')),
                secondary_y=True,
            )
            
            # Set y-axes titles
            fig.update_yaxes(title_text="Power (kW)", secondary_y=False)
            fig.update_yaxes(title_text="Battery SOC (%)", secondary_y=True, range=[0, 100])
            
            # Update layout
            fig.update_layout(
                title="Microgrid Power Flow",
                xaxis_title="Time",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                height=500,
                template="plotly_dark"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            # Energy sources and loads breakdown
            fig = go.Figure()
            
            # Stacked area for generation
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['solar_generation'],
                name='Solar Generation',
                stackgroup='generation',
                line=dict(width=0.5, color='gold'),
                mode='lines'
            ))
            
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['wind_generation'],
                name='Wind Generation',
                stackgroup='generation',
                line=dict(width=0.5, color='lightblue'),
                mode='lines'
            ))
            
            # Stacked area for loads
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['base_load'],
                name='Base Load',
                stackgroup='load',
                line=dict(width=0.5, color='red'),
                mode='lines'
            ))
            
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['ev_load'],
                name='EV Charging',
                stackgroup='load',
                line=dict(width=0.5, color='purple'),
                mode='lines'
            ))
            
            # Update layout
            fig.update_layout(
                title="Energy Sources & Loads",
                xaxis_title="Time",
                yaxis_title="Power (kW)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                height=500,
                template="plotly_dark"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            # Battery and grid details
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                             vertical_spacing=0.1,
                             subplot_titles=("Battery State", "Grid Interaction"))
            
            # Battery SOC and power
            fig.add_trace(
                go.Scatter(x=df['timestamp'], y=df['battery_soc']*100, 
                         name="Battery SOC", line=dict(color='green')),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Bar(x=df['timestamp'], y=df['battery_power'],
                     name="Battery Power (charge/discharge)", 
                     marker_color=np.where(df['battery_power'] > 0, 'lightgreen', 'pink')),
                row=2, col=1
            )
            
            # Grid import/export
            fig.add_trace(
                go.Bar(x=df['timestamp'], y=df['grid_import'],
                     name="Grid Import", marker_color='orange'),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Bar(x=df['timestamp'], y=-df['grid_export'],
                     name="Grid Export", marker_color='blue'),
                row=2, col=1
            )
            
            # Update layout
            fig.update_layout(
                title="Battery & Grid Details",
                xaxis_title="Time",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                height=600,
                template="plotly_dark"
            )
            
            # Update y-axes titles
            fig.update_yaxes(title_text="Battery SOC (%)", row=1, col=1, range=[0, 100])
            fig.update_yaxes(title_text="Power (kW)", row=2, col=1)
            
            st.plotly_chart(fig, use_container_width=True)
            
            fig.add_trace(go.Scatter(
                x=df['timestamp'], 
                y=-df['grid_export'], 
                name='Grid Export',
                stackgroup='one',
                line=dict(color='#9C27B0')
            ))
            
            # Add a line at y=0
            fig.add_shape(
                type="line",
                x0=df['timestamp'].min(),
                y0=0,
                x1=df['timestamp'].max(),
                y1=0,
                line=dict(color="white", width=1, dash="dash")
            )
            
            fig.update_layout(
                title="Grid Interaction",
                xaxis_title="Time",
                yaxis_title="Power (kW)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                template="plotly_dark"
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    def render_controls(self):
        """Render the simulation controls."""
        st.subheader("Simulation Controls")
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("⏮️ Reset"):
                self.reset_simulation()
        
        with col2:
            if st.session_state.simulation_running:
                if st.button("⏸️ Pause"):
                    self.pause_simulation()
            else:
                if st.button("▶️ Start"):
                    self.start_simulation()
        
        with col3:
            # Show simulation progress
            if st.session_state.simulation_data:
                progress = min(1.0, st.session_state.current_step / self.max_steps)
                st.progress(progress, f"Simulation Progress: {st.session_state.current_step}/{self.max_steps} steps")
            else:
                st.progress(0, "Simulation not started")

# Create and run the dashboard
if __name__ == "__main__":
    dashboard = MicrogridDashboard()
    dashboard.render_dashboard()
