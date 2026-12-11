import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 直接加载config.py中的Config类和config对象
import importlib.util
spec = importlib.util.spec_from_file_location("config_module", 
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config.py')))
config_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_module)

# 暴露config对象
config = config_module.config
