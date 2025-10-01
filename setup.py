from setuptools import setup, find_packages

setup(
    name="ai_microgrid_simulator",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "plotly>=5.3.0",
        "streamlit>=1.10.0",
        "gym>=0.21.0",
        "torch>=1.9.0",
        "stable-baselines3>=1.4.0"
    ],
    python_requires=">=3.8",
)
