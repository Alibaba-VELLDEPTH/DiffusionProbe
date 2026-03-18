# 解决方案：aggregate_layers 参数错误

## 问题原因

发现了**两个版本**的 `flux_attention_hook.py` 文件：

1. `/data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe/diffusion_probe/data_collection/flux_attention_hook.py`
2. `/data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test/diffusion_probe/data_collection/flux_attention_hook.py`

你的代码可能导入了旧版本的文件。

## 已完成的修复

✓ 已将更新后的文件复制到两个目录
✓ 已清理所有 `__pycache__` 缓存

## 解决步骤

### 1. 重启Python环境

**必须重启**你的Python进程（Jupyter kernel或Python解释器）

### 2. 检查导入路径

运行检查脚本：

```bash
cd /data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test
python check_import.py
```

这会显示：
- 当前的 sys.path
- 实际导入的文件路径
- 是否成功初始化

### 3. 确保正确的导入

在你的代码开头：

```python
import sys

# 确保使用正确的路径
sys.path.insert(0, "/root/autodl-tmp/DiffusionProbe")

# 或者使用绝对路径
sys.path.insert(0, "/data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test")

from diffusion_probe.data_collection.flux_attention_hook import (
    AttentionHookConfig,
    create_flux_hook
)

# 测试
config = AttentionHookConfig(
    aggregate_layers=True,
    only_last_n_layers=10
)

print(f"✓ aggregate_layers = {config.aggregate_layers}")
print(f"✓ only_last_n_layers = {config.only_last_n_layers}")
```

## 验证修改

两个文件都已更新，可以验证：

```bash
# 检查第一个文件
grep "aggregate_layers" /data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe/diffusion_probe/data_collection/flux_attention_hook.py

# 检查第二个文件
grep "aggregate_layers" /data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test/diffusion_probe/data_collection/flux_attention_hook.py
```

两个都应该显示：
```python
aggregate_layers: bool = False  # Average attention maps across layers
```

## 如果还是不行

1. **完全退出Python/Jupyter**
2. **删除所有缓存**：
   ```bash
   cd /data1/huangbukun/DiffusionProbe
   find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null
   find . -name "*.pyc" -delete 2>/dev/null
   ```
3. **重新启动Python**
4. **运行 check_import.py 确认导入路径**

## 推荐做法

为了避免混淆，建议只使用一个目录。在你的代码中明确指定：

```python
import sys
# 使用 DiffusionProbe-test 目录
sys.path.insert(0, "/data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test")
```

或者设置环境变量：

```bash
export PYTHONPATH="/data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test:$PYTHONPATH"
```
