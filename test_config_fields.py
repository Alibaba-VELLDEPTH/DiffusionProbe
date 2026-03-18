"""Test script to verify AttentionHookConfig has the new fields."""
import sys
import importlib.util

# Direct file import to bypass __init__.py
spec = importlib.util.spec_from_file_location(
    "flux_attention_hook",
    "/data1/huangbukun/DiffusionProbe/DiffusionProbe/DiffusionProbe-test/diffusion_probe/data_collection/flux_attention_hook.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

AttentionHookConfig = module.AttentionHookConfig

print("=" * 60)
print("AttentionHookConfig Field Check")
print("=" * 60)

# Check all fields
print("\nAll fields in AttentionHookConfig:")
for field_name in sorted(AttentionHookConfig.__dataclass_fields__.keys()):
    field = AttentionHookConfig.__dataclass_fields__[field_name]
    default = field.default if field.default is not field.default_factory else field.default_factory
    print(f"  {field_name}: {default}")

# Test initialization
print("\n" + "=" * 60)
print("Test Initialization")
print("=" * 60)

config = AttentionHookConfig(
    aggregate_layers=True,
    only_last_n_layers=10
)

print(f"\nconfig.aggregate_layers = {config.aggregate_layers}")
print(f"config.only_last_n_layers = {config.only_last_n_layers}")

# Check if attributes exist
print("\n" + "=" * 60)
print("Attribute Check")
print("=" * 60)

print(f"hasattr(config, 'aggregate_layers'): {hasattr(config, 'aggregate_layers')}")
print(f"hasattr(config, 'only_last_n_layers'): {hasattr(config, 'only_last_n_layers')}")

print("\n✓ All checks passed!")
