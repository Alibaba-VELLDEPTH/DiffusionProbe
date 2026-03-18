# FLUX Cross-Attention 正确的拼接顺序

## 重要更新

根据实际测试，FLUX的Q和K拼接顺序是：**先txt后img**

## 实际Shape

- **Query/Key**: `[B, Heads, Seq, Head_dim]` = `[1, 24, 4608, 128]`
- **Sequence拼接**: `[txt(0:512), img(512:4608)]`
- **Total Seq**: `512 + 4096 = 4608`

## Cross-Attention计算

```python
# 提取
q_img = q[:, :, 512:4608, :]  # Image queries
k_txt = k[:, :, 0:512, :]     # Text keys

# 计算
attn = softmax(q_img @ k_txt.T / sqrt(d_k))  # [B, Heads, 4096, 512]

# 聚合heads
attn = attn.mean(dim=1)  # [B, 4096, 512]
```

## 使用示例

```python
from diffusion_probe.data_collection.flux_attention_hook import (
    AttentionHookConfig,
    create_flux_hook
)

config = AttentionHookConfig(
    capture_cross_attention=True,
    capture_self_attention=False,
    store_fp16=True,
    store_on_cpu=True,
    aggregate_layers=True,     # 平均所有layers
    only_last_n_layers=10,     # 只要最后10层
    img_seq_len=4096,          # 512x512图像
    txt_seq_len=512,           # 文本序列
)

hook = create_flux_hook(
    pipeline.transformer,
    config=config,
    height=512,
    width=512,
    txt_seq_len=512
)

# 生成图像
image = pipeline(prompt, callback=callback).images[0]

# 聚合并保存
hook.aggregate_and_store()

# 获取结果
attention_maps = hook.get_attention_maps()

# 输出shape: [B, img_seq, txt_seq] = [1, 4096, 512]
```

## 输出格式

```python
{
    timestep: [
        {
            'layer_name': 'aggregated',
            'weights': torch.Tensor,  # [1, 4096, 512] - heads已聚合
            'num_layers_aggregated': 10
        }
    ]
}
```

## 可视化

```python
import matplotlib.pyplot as plt

# 获取attention
attn = attention_maps[10][0]['weights']  # [1, 4096, 512]
attn = attn[0]  # [4096, 512]

# Reshape到空间维度
H, W = 64, 64  # 512/8
attn_spatial = attn.reshape(H, W, 512)  # [64, 64, 512]

# 可视化对某个token的attention
token_idx = 0
plt.imshow(attn_spatial[:, :, token_idx].cpu().numpy(), cmap='hot')
plt.title(f"Attention to token {token_idx}")
plt.colorbar()
plt.show()
```

## 不同分辨率的序列长度

| 分辨率 | img_seq_len | txt_seq_len | Total |
|--------|-------------|-------------|-------|
| 512x512 | 4096 | 512 | 4608 |
| 768x768 | 9216 | 512 | 9728 |
| 1024x1024 | 16384 | 512 | 16896 |

公式：`img_seq_len = (height // 8) * (width // 8)`

## 关键点

1. ✓ **拼接顺序**: `[txt, img]` 不是 `[img, txt]`
2. ✓ **Heads自动聚合**: 输出已经平均了所有attention heads
3. ✓ **内存优化**: 只保存聚合后的结果
4. ✓ **Shape自动检测**: 代码会自动检测Q/K的shape并调整
