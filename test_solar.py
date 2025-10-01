import sys
import os

# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from src.environment.solar import SolarFarm
    print("Successfully imported SolarFarm class!")
    print(f"SolarFarm class: {SolarFarm}")
except ImportError as e:
    print(f"Error importing SolarFarm: {e}")
    print("Troubleshooting steps:")
    print("1. Check if the file exists:", os.path.exists("src/environment/solar.py"))
    print("2. Check file permissions:", os.access("src/environment/solar.py", os.R_OK))
    print("3. Check file content:")
    try:
        with open("src/environment/solar.py", 'r', encoding='utf-8') as f:
            content = f.read()
            print(f"File size: {len(content)} bytes")
            print("First 100 chars:", content[:100])
            print("Last 100 chars:", content[-100:] if len(content) > 100 else content)
    except Exception as e:
        print(f"Error reading file: {e}")
