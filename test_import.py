#!/usr/bin/env python3
import sys
import os

os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"  # 避免每次弹 EULA 提示

# 关键：先 import isaacsim，帮你把 Omniverse 运行时挂好
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})  # True=无窗口

# Add LabUtopia to path
LABUTOPIA_ROOT = os.path.dirname(os.path.abspath(__file__))
if LABUTOPIA_ROOT not in sys.path:
    sys.path.insert(0, LABUTOPIA_ROOT)

print(f"Python path: {sys.path[:5]}")
print(f"LabUtopia root: {LABUTOPIA_ROOT}")

# Test importing utils
print("\n1. Importing utils...")
import utils
print(f"✓ utils imported from: {utils.__file__}")

# Test importing utils.object_utils
print("\n2. Importing utils.object_utils...")
from utils import object_utils
print(f"✓ object_utils imported")

# Test importing from utils.object_utils
print("\n3. Importing ObjectUtils class...")
from utils.object_utils import ObjectUtils
print(f"✓ ObjectUtils class imported")

# Test importing factories.task_factory
print("\n4. Importing factories.task_factory...")
from factories import task_factory
print(f"✓ task_factory imported")

# Test importing tasks.base_task
print("\n5. Importing tasks.base_task...")
from tasks import base_task
print(f"✓ base_task imported")

print("\n✅ All imports successful!")
simulation_app.close()
