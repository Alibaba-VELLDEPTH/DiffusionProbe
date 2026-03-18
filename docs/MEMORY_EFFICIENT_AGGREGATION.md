# 内存优化：只保存后10层的平均Attention Map

## 问题

保存每一层的Q和K会消耗大量内存。我们需要：
1. 只hook single_transformer_blocks的后10层
2. 自动计算cross-attention map
3. 将这10层的attention map平均
4. 只保存平均后的结果

## 解决方案

### 配置参数

```python
config = AttentionHookConfig(
    # 只捕获cross-attention
    capture_cross_attention=True,
    capture_self_attention=False,

    # 内存优化
    store_fp16=True,        # 使用FP16节省内存
    store_on_cpu=True,      # 立即移到CPU

    # 聚合选项
    aggregate_heads=True,   # 平均所有attention heads
    aggregate_layers=True,  # 平均所有layers（关键！）
    only_last_n_layers=10,  # 只捕获最后10层（关键！）

    # FLUX序列长度
    img_seq_len=16384,      # 1024x1024图像
    txt_seq_len=512,        # 文本序列长度
)
```

### 完整代码示例

```python
import torch
from diffusers import FluxPipeline
from diffusion_probe.data_collection.flux_attention_hook import (
    create_flux_hook,
    AttentionHookConfig
)
import pickle

# 1. 加载模型
pipeline = FluxPipeline.from_pretrained(
    "/root/autodl-tmp/FLUX",
    torch_dtype=torch.float16
).to("cuda")

# 2. 配置hook
config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
    store_fp16=True,
    store_on_cpu=True,
    aggregate_heads=True,      # 平均heads
    aggregate_layers=True,     # 平均layers
    only_last_n_layers=10,     # 只要最后10层
)

hook = create_flux_hook(
    pipeline.transformer,
    config=config,
    height=1024,
    width=1024,
    txt_seq_len=512
)

# 3. 生成图像
def callback(pipeline, step, timestep, callback_kwargs):
    hook.set_timestep(step)
    return {}

image = pipeline(
    prompt="A cat wearing a hat",
    height=1024,
    width=1024,
    num_inference_steps=20,
    callback_on_step_end=callback,
    callback_on_step_end_tensor_inputs=["latents"],
).images[0]

# 4. 聚合attention maps
hook.aggregate_and_store()

# 5. 获取结果
attention_maps = hook.get_attention_maps()

# 6. 保存
with open("aggregated_attention.pkl", 'wb') as f:
    pickle.dump(attention_maps, f)

hook.remove_hooks()
```

## 输出格式

```python
{
    timestep_0: [
        {
            'layer_name': 'aggregated',
            'layer_idx': -1,
            'timestep': 0,
            'weights': torch.Tensor,  # [1, 1, img_seq, txt_seq] (已平均heads)
            'is_cross_attention': True,
            'num_layers_aggregated': 10  # 聚合了10层
        }
    ],
    timestep_1: [...],
    ...
}
```

## 内存节省

### 之前（保存所有层）
- 每层：`[B, Heads, img_seq, txt_seq]` = `[1, 24, 16384, 512]` ≈ 800MB (FP32)
- 38层 × 20步 = 760个attention maps ≈ 600GB

### 现在（只保存后10层的平均）
- 聚合后：`[1, 1, 16384, 512]` ≈ 33MB (FP32) 或 17MB (FP16)
- 20步 = 20个aggregated maps ≈ 340MB (FP16)

**内存节省：~1800倍**

## 工作原理

1. **Hook注册时**：
   - 统计总层数
   - 只在最后N层注册hook

2. **Forward时**：
   - 检查layer_idx，跳过前面的层
   - 捕获Q和K
   - 计算cross-attention
   - 存入临时buffer（不存入最终store）

3. **生成完成后**：
   - 调用`hook.aggregate_and_store()`
   - Stack所有层的attention maps
   - 沿layer维度平均
   - 只保存平均结果

## 可视化

```python
import matplotlib.pyplot as plt
import pickle

# 加载
with open("aggregated_attention.pkl", 'rb') as f:
    attention_maps = pickle.load(f)

# 获取某个timestep的attention
timestep = 10
attn = attention_maps[timestep][0]['weights']  # [1, 1, 16384, 512]

# 去掉batch和head维度
attn = attn[0, 0]  # [16384, 512]

# Reshape到空间维度
H, W = 128, 128  # 1024/8
attn_spatial = attn.reshape(H, W, -1)  # [128, 128, 512]

# 可视化对第一个token的attention
plt.figure(figsize=(10, 10))
plt.imshow(attn_spatial[:, :, 0].cpu().numpy(), cmap='hot')
plt.colorbar()
plt.title(f"Aggregated Attention to Token 0 (Timestep {timestep})")
plt.savefig("attention_vis.png")
```

## 注意事项

1. **必须调用aggregate_and_store()**：
   - 生成完成后必须调用此方法
   - 否则只会有空的attention_store

2. **只适用于single_transformer_blocks**：
   - 这个方法假设你hook的是single_transformer_blocks
   - 如果要hook其他blocks，需要调整layer_pattern

3. **序列长度必须正确**：
   - `img_seq_len = (height // 8) * (width // 8)`
   - `txt_seq_len` 通常是512

## 运行示例

```bash
cd /data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test
python examples/flux_last10_layers_aggregated.py
```

输出将保存在：
- `./data/flux_attention_maps/last10_aggregated/aggregated_attention_maps.pkl`
- `./data/flux_attention_maps/last10_aggregated/generated_image.png`
- `./data/flux_attention_maps/last10_aggregated/prompt.txt`
