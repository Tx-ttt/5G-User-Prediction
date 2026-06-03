"""
环境测试脚本
用于验证 Python 环境和必要库是否安装成功
"""

import sys
print(f"Python 版本: {sys.version}")

# 测试必要的库
try:
    import pandas
    print(f"✅ pandas 已安装 (版本: {pandas.__version__})")
except ImportError:
    print("❌ pandas 未安装")

try:
    import numpy
    print(f"✅ numpy 已安装 (版本: {numpy.__version__})")
except ImportError:
    print("❌ numpy 未安装")

try:
    import sklearn
    print(f"✅ scikit-learn 已安装 (版本: {sklearn.__version__})")
except ImportError:
    print("❌ scikit-learn 未安装")

try:
    import lightgbm
    print(f"✅ lightgbm 已安装 (版本: {lightgbm.__version__})")
except ImportError:
    print("❌ lightgbm 未安装")

try:
    import shap
    print("✅ shap 已安装")
except ImportError:
    print("❌ shap 未安装")

print("\n" + "="*50)
print("如果所有库都显示 ✅，说明环境配置成功！")
print("="*50)
