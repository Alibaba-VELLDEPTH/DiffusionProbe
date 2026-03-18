# 如何解决 aggregate_layers 属性不存在的问题

## 问题原因

如果你在Python中初始化`AttentionHookConfig`时发现没有`aggregate_layers`属性，可能是以下原因：

### 1. Python模块缓存

Python会缓存已导入的模块。如果你在修改代码前已经导入了模块，Python会继续使用旧版本。

**解决方法：**

#### 在Jupyter Notebook中：
```python
# 重启kernel
# 或者使用自动重载
%load_ext autoreload
%autoreload 2
```

#### 在交互式Python中：
```python
# 退出并重新启动Python
exit()
```

#### 在脚本中：
```python
# 强制重新加载模块
import importlib
import diffusion_probe.data_collection.flux_attention_hook as hook_module
importlib.reload(hook_module)
from diffusion_probe.data_collection.flux_attention_hook import AttentionHookConfig
```

### 2. 多个版本的文件

检查是否有多个版本的文件：

```bash
find . -name "flux_attention_hook.py" -type f
```

确保你修改的是正确的文件。

### 3. __pycache__ 缓存

删除Python字节码缓存：

```bash
cd /data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete
```

## 验证修改

运行以下命令验证字段已添加：

```bash
grep -A 2 "aggregate_layers\|only_last_n_layers" \
  diffusion_probe/data_collection/flux_attention_hook.py
```

应该看到：
```python
aggregate_layers: bool = False  # Average attention maps across layers
only_last_n_layers: Optional[int] = None  # Only capture last N layers (e.g., 10)
```

## 正确的使用方式

```python
# 方式1：直接初始化
from diffusion_probe.data_collection.flux_attention_hook import AttentionHookConfig

config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
    store_fp16=True,
    store_on_cpu=True,
    aggregate_heads=True,
    aggregate_layers=True,      # 新字段
    only_last_n_layers=10,      # 新字段
    img_seq_len=16384,
    txt_seq_len=512
)

# 验证
print(f"aggregate_layers: {config.aggregate_layers}")
print(f"only_last_n_layers: {config.only_last_n_layers}")
```

## 完整的工作流程

```python
# 1. 清理缓存（在终端中）
# cd /data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test
# find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null

# 2. 重新启动Python/Jupyter

# 3. 导入并使用
import sys
sys.path.append("/root/autodl-tmp/DiffusionProbe")

from diffusion_probe.data_collection.flux_attention_hook import (
    AttentionHookConfig,
    create_flux_hook
)

config = AttentionHookConfig(
    aggregate_layers=True,
    only_last_n_layers=10
)

print(f"✓ aggregate_layers = {config.aggregate_layers}")
print(f"✓ only_last_n_layers = {config.only_last_n_layers}")
```

## 如果还是不行

直接查看文件确认修改：

```bash
cat diffusion_probe/data_collection/flux_attention_hook.py | grep -A 5 "class AttentionHookConfig"
```

应该能看到完整的类定义，包括新添加的字段。
