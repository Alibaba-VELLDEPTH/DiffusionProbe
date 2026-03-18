import pickle
from pathlib import Path

def inspect_attention_pkl(pkl_path):
    pkl_path = Path(pkl_path)
    if not pkl_path.exists():
        print(f"File not found: {pkl_path}")
        return

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        print(f"Unexpected format: expected dict, got {type(data)}")
        return

    print(f"Loaded attention maps for {len(data)} timesteps\n")

    for timestep, layers in data.items():
        print(f"Timestep {timestep}: {len(layers)} layers")
        for i, layer_data in enumerate(layers):
            layer_name = layer_data.get('layer_name')
            is_cross = layer_data.get('is_cross_attention')
            query = layer_data.get('query')
            key = layer_data.get('key')
            weights = layer_data.get('weights')

            query_shape = query.shape if query is not None else None
            key_shape = key.shape if key is not None else None
            weights_shape = weights.shape if weights is not None else None

            print(f"  Layer {i}: {layer_name}")
            print(f"    Cross-attention: {is_cross}")
            print(f"    Query shape: {query_shape}")
            print(f"    Key shape:   {key_shape}")
            print(f"    Weights shape: {weights_shape}")
        print("-" * 60)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Inspect FLUX attention .pkl file")
    parser.add_argument("pkl_file", type=str, help="Path to attention_maps.pkl")
    args = parser.parse_args()

    inspect_attention_pkl(args.pkl_file)
