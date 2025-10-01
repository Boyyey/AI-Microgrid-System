# 🏭 AI-Powered Smart Microgrid Simulator & Optimization Platform

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/Contributions-Welcome-brightgreen.svg" alt="Contributions Welcome">
  <img src="https://img.shields.io/badge/Version-1.0.0-yellow.svg" alt="Version 1.0.0">
</div>

## 🌟 Overview

The AI Microgrid Simulator is a cutting-edge platform that leverages artificial intelligence to optimize energy management in modern microgrids. This sophisticated simulation environment combines advanced machine learning techniques with power system modeling to create a realistic and extensible framework for microgrid research, development, and education.

As the world transitions toward renewable energy, microgrids have emerged as a critical component of resilient and sustainable energy infrastructure. This project provides a comprehensive toolkit for simulating, analyzing, and optimizing microgrid operations under various conditions and constraints.

## 🎯 Key Features

### 🔄 Advanced Energy Management
- **Hybrid Renewable Integration**: Seamlessly combine solar PV, wind turbines, and other renewable sources
- **Intelligent Storage Control**: AI-optimized battery management with degradation modeling
- **Demand Response**: Smart load management with priority-based scheduling
- **Grid Interaction**: Dynamic pricing and net metering support

### 🤖 AI & Machine Learning
- **Reinforcement Learning**: Implement and train custom RL agents using Stable-Baselines3
- **Multiple Control Strategies**: Compare rule-based, optimization-based, and learning-based approaches
- **Predictive Analytics**: Forecast energy generation and consumption patterns
- **Transfer Learning**: Pre-trained models for quick deployment

### 📊 Comprehensive Visualization
- **Interactive Dashboard**: Real-time monitoring and control through Streamlit
- **3D Visualization**: Intuitive representation of microgrid components
- **Performance Analytics**: Detailed metrics and KPIs for system evaluation
- **Scenario Comparison**: Side-by-side analysis of different control strategies

### ⚙️ Technical Capabilities
- **Modular Architecture**: Easily extensible component-based design
- **High-Fidelity Simulation**: Physics-based models for accurate results
- **Hardware-in-the-Loop**: Support for physical device integration
- **Multi-timescale Simulation**: From milliseconds to years

### 🌍 Sustainability Focus
- **Carbon Footprint Tracking**: Monitor and minimize environmental impact
- **Renewable Penetration Analysis**: Optimize clean energy utilization
- **Economic Assessment**: Calculate LCOE and ROI for different configurations

## 🚀 Getting Started

### 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- (Optional) CUDA-enabled GPU for accelerated training

### 🛠 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/boyyey/ai-microgrid-system.git
   cd ai-microgrid-system
   ```

2. **Create and activate a virtual environment** (recommended):
   ```bash
   # On Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**:
   ```bash
   python -c "import gym, stable_baselines3; print('Installation successful!')"
   ```

## 🏃 Quick Start

### Running the Simulation

1. **Launch the interactive dashboard**:
   ```bash
   streamlit run dashboard.py
   ```

2. **Run a simulation with baseline controller**:
   ```bash
   python src/run_simulation.py --controller rule_based --duration 168
   ```

3. **Train an RL agent**:
   ```bash
   python src/train_rl.py --algorithm PPO --timesteps 100000
   ```

### Example: Creating a Custom Microgrid Configuration

```python
from src.environment.microgrid import Microgrid, MicrogridConfig

# Define microgrid configuration
config = MicrogridConfig(
    solar_capacity=150.0,      # kW
    wind_capacity=200.0,       # kW
    battery_capacity=500.0,    # kWh
    battery_efficiency=0.95,   # 95% round-trip efficiency
    initial_soc=0.5,           # 50% initial state of charge
    max_grid_power=100.0,      # kW
    num_ev_chargers=4,         # Number of EV charging stations
    control_mode='economic'     # Control strategy
)

# Initialize microgrid
microgrid = Microgrid(config=config)
```

## 🧩 System Architecture

### Core Components

1. **Simulation Engine**
   - Discrete-event simulation core
   - Physics-based component models
   - Multi-timescale simulation capabilities

2. **Control System**
   - Hierarchical control architecture
   - Multiple control strategies
   - Real-time optimization

3. **AI/ML Framework**
   - Reinforcement learning environment
   - Supervised learning models
   - Anomaly detection

4. **Visualization Layer**
   - Real-time monitoring
   - 3D visualization
   - Performance analytics

### Data Flow

```mermaid
graph TD
    A[Weather Data] --> B[Generation Forecast]
    C[Load Profiles] --> D[Demand Forecast]
    B --> E[Energy Management System]
    D --> E
    E --> F[Control Actions]
    F --> G[Microgrid Components]
    G --> H[Performance Metrics]
    H --> I[Feedback Loop]
    I --> E
```

## 📚 Documentation

### Project Structure

```
ai-microgrid-system/
├── data/                   # Simulation data and datasets
│   ├── weather/            # Weather data files
│   ├── load_profiles/      # Typical load profiles
│   └── results/            # Simulation outputs
├── docs/                   # Documentation
├── notebooks/              # Example notebooks
├── src/                    # Source code
│   ├── environment/        # Microgrid simulation
│   │   ├── components/     # Component models
│   │   ├── controllers/    # Control algorithms
│   │   └── utils/         # Helper functions
│   ├── ai/                # AI/ML components
│   │   ├── rl/            # Reinforcement learning
│   │   └── forecasting/   # Prediction models
│   └── visualization/     # Visualization tools
├── tests/                 # Unit and integration tests
├── dashboard.py           # Streamlit dashboard
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

### Key Modules

- **Microgrid Environment** (`src/environment/`)
  - `microgrid.py`: Core simulation class
  - `components/`: Battery, solar, wind, load models
  - `controllers/`: Different control strategies

- **AI/ML Components** (`src/ai/`)
  - `rl/`: Reinforcement learning agents and environments
  - `forecasting/`: Time series prediction models
  - `optimization/`: Mathematical optimization techniques

## 🧪 Testing

Run the test suite with:

```bash
pytest tests/
```

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

Please read our [Contributing Guidelines](CONTRIBUTING.md) for more details.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 References & Resources

### Academic Papers
- [Reinforcement Learning for Microgrid Energy Management](https://example.com/paper1)
- [Optimal Control of Hybrid Renewable Energy Systems](https://example.com/paper2)

### Related Projects
- [OpenEMS](https://openems.de/)
- [GridLAB-D](https://www.gridlabd.org/)
- [OpenDSS](https://www.epri.com/pages/sa/opendss)

### Useful Resources
- [Stable Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [OpenAI Gym](https://gym.openai.com/)
- [Pandapower](https://pandapower.readthedocs.io/)

## 📬 Contact

For questions or feedback, please open an issue or contact us at [email@example.com](mailto:email@example.com).

## 🙏 Acknowledgments

- This project was inspired by the need for sustainable energy solutions
- Special thanks to the open-source community for their invaluable contributions
- Built with ❤️ by [Your Name/Organization]

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/boyyey/ai-microgrid-system.git
   cd ai-microgrid-system
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ Quick Start

1. Run the simulation with baseline controller:
   ```bash
   python run_simulation.py --controller baseline
   ```

2. Train the RL controller:
   ```bash
   python train_rl.py --episodes 1000
   ```

3. Launch the dashboard:
   ```bash
   streamlit run dashboard.py
   ```

## 📊 Project Structure

```
microgrid-ai/
├── data/               # Solar + demand datasets
├── src/                # Source code
│   ├── environment/    # Microgrid simulation environment
│   ├── controllers/    # Control algorithms
│   ├── models/         # RL models
│   └── utils/          # Utility functions
├── notebooks/          # Jupyter notebooks for analysis
├── tests/              # Unit tests
├── dashboard.py        # Streamlit dashboard
├── train_rl.py         # RL training script
└── run_simulation.py   # Main simulation runner
```

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 References

- [Stable Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [OpenAI Gym](https://gym.openai.com/)
- [Pandapower](https://pandapower.readthedocs.io/)

## 🙏 Acknowledgments

- Inspired by real-world microgrid optimization challenges
- Built with amazing open-source libraries
