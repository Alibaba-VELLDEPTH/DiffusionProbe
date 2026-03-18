# FLUX Attention Map Extraction

这个模块提供了从 FLUX 模型中提取 cross-attention map 的工具，用于创建训练数据集。

## 功能特性

- **灵活的 Hook 系统**: 通过 forward hook 拦截 transformer 中的 attention 层
- **精细控制**: 可以选择特定层、特定类型的 attention（self/cross）
- **内存优化**: 支持 FP16 存储、CPU 转移、attention head 聚合、下采样等
- **批量处理**: 高效处理多个 prompt
- **完整元数据**: 保存 layer 名称、timestep、attention 类型等信息

## 安装依赖

```bash
pip install torch diffusers transformers accelerate
```

## 快速开始

### 1. 基础用法

```python
from diffusers import FluxPipeline
from diffusion_probe.data_collection.flux_attention_hook import create_flux_hook

# 加载模型
pipeline = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-dev",
    torch_dtype=torch.float16
).to("cuda")

# 创建 hook
hook = create_flux_hook(pipeline.transformer)

# 生成图像并捕获 attention
def callback(step, timestep, latents):
    hook.set_timestep(step)

image = pipeline(
    prompt="A beautiful landscape",
    callback=callback,
    callback_steps=1
).images[0]

# 获取 attention maps
attention_maps = hook.get_attention_maps()

# 清理
hook.remove_hooks()
```

### 2. 只提取 Cross-Attention

```python
from diffusion_probe.data_collection.flux_attention_hook import (
    FluxAttentionHook,
    AttentionHookConfig
)

# 配置只捕获 cross-attention
config = AttentionHookConfig(
    capture_self_attention=False,
    capture_cross_attention=True,
    store_fp16=True,
    aggregate_heads=True  # 对 attention heads 取平均
)

hook = FluxAttentionHook(config)
hook.register_hooks(pipeline.transformer)
```

### 3. 选择特定层

```python
# 发现所有 attention 层
attention_layers = []
for name, module in pipeline.transformer.named_modules():
    if 'attn' in name.lower():
        attention_layers.append(name)

# 只选择中间层
mid_layers = attention_layers[10:20]

config = AttentionHookConfig(
    layer_names=mid_layers,
    capture_cross_attention=True
)

hook = FluxAttentionHook(config)
hook.register_hooks(pipeline.transformer)
```

### 4. 使用命令行工具

```bash
# 单个 prompt
python -m diffusion_probe.data_collection.extract_flux_attention \
    --model_path "black-forest-labs/FLUX.1-dev" \
    --prompt "A beautiful sunset" \
    --save_dir "./data/flux_attention_maps"

# 从文件读取多个 prompts
python -m diffusion_probe.data_collection.extract_flux_attention \
    --model_path "black-forest-labs/FLUX.1-dev" \
    --prompts_file prompts.txt \
    --save_dir "./data/flux_attention_maps" \
    --num_inference_steps 50
```

### 5. 运行示例

```bash
# 运行所有示例
python examples/flux_attention_examples.py

# 运行特定示例
python examples/flux_attention_examples.py --example 2
```

## 配置选项

### AttentionHookConfig

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `layer_names` | List[str] | None | 要捕获的特定层名称列表 |
| `layer_pattern` | str | None | 层名称的正则表达式模式 |
| `layer_indices` | List[int] | None | 要捕获的层索引列表 |
| `capture_self_attention` | bool | True | 是否捕获 self-attention |
| `capture_cross_attention` | bool | True | 是否捕获 cross-attention |
| `store_on_cpu` | bool | True | 立即转移到 CPU 以节省显存 |
| `store_fp16` | bool | True | 转换为 FP16 以节省内存 |
| `aggregate_heads` | bool | False | 对 attention heads 取平均 |
| `downsample_factor` | int | None | 下采样因子（如 2 表示尺寸减半）|

## 数据格式

提取的 attention map 保存为以下格式：

```
data/flux_attention_maps/
├── sample_000000/
│   ├── metadata.pkl          # 元数据（prompt, sample_id 等）
│   ├── timestep_000.pkl      # 第 0 步的 attention maps
│   ├── timestep_001.pkl      # 第 1 步的 attention maps
│   ├── ...
│   └── generated_image.png   # 生成的图像
├── sample_000001/
│   └── ...
```

每个 timestep 文件包含一个列表，每个元素是一个字典：

```python
{
    'layer_name': str,              # 层名称
    'layer_idx': int,               # 层索引
    'timestep': int,                # 时间步
    'is_cross_attention': bool,     # 是否为 cross-attention
    'weights': torch.Tensor,        # attention 权重 [batch, heads, seq, seq]
    'original_shape': tuple         # 原始形状
}
```

## 内存优化建议

处理大量数据时的建议：

1. **使用 FP16**: `store_fp16=True`
2. **聚合 heads**: `aggregate_heads=True` 可以减少 8-16 倍内存
3. **下采样**: `downsample_factor=2` 可以减少 4 倍内存
4. **只捕获 cross-attention**: `capture_self_attention=False`
5. **选择特定层**: 使用 `layer_indices` 只捕获关键层
6. **批量处理**: 每处理几个样本就保存并清空内存

示例配置（内存友好）：

```python
config = AttentionHookConfig(
    capture_self_attention=False,
    capture_cross_attention=True,
    store_fp16=True,
    aggregate_heads=True,
    downsample_factor=2,
    layer_indices=[5, 10, 15, 20]  # 只选择几个关键层
)
```

## 与 DiffusionProbe 集成

提取的 attention maps 可以直接用于 DiffusionProbe 的训练：

```python
from diffusion_probe.training.dataset import AttentionDataset
from diffusion_probe.training.trainer import Trainer

# 加载提取的 attention maps
# ... (加载代码)

# 创建数据集
dataset = AttentionDataset(
    combined_indices,
    scores,
    timesteps,
    samples_list,
    mode='clip'
)

# 训练
trainer = Trainer(model, train_loader, val_loader, ...)
trainer.train(num_epochs=100)
```

## 常见问题

### Q: 如何找到 FLUX 中的 cross-attention 层？

A: 运行以下代码查看所有层：

```python
for name, module in pipeline.transformer.named_modules():
    print(name, type(module).__name__)
```

### Q: 内存不足怎么办？

A: 尝试以下方法：
1. 减少 `num_inference_steps`
2. 使用更激进的内存优化配置
3. 减少捕获的层数
4. 降低图像分辨率

### Q: 如何验证提取的 attention maps？

A: 运行示例 5 进行分析：

```bash
python examples/flux_attention_examples.py --example 5
```

## 许可证

与 DiffusionProbe 主项目相同。
