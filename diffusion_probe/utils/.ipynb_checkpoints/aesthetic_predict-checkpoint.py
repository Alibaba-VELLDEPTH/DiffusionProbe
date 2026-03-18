import os
from PIL import Image
import torch
import torch.nn as nn
import pytorch_lightning as pl
import clip
import numpy as np

from warnings import filterwarnings
filterwarnings("ignore")


##### MLP定义（保持和训练时一致）
class MLP(pl.LightningModule):
    def __init__(self, input_size, xcol='emb', ycol='avg_rating'):
        super().__init__()
        self.input_size = input_size
        self.xcol = xcol
        self.ycol = ycol
        self.layers = nn.Sequential(
            nn.Linear(self.input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.layers(x)


def normalized(a, axis=-1, order=2):
    l2 = np.atleast_1d(np.linalg.norm(a, order, axis))
    l2[l2 == 0] = 1
    return a / np.expand_dims(l2, axis)


##### 参数设置 #####
image_folder = "/root/autodl-tmp/inference_outputs"  # 你的图片文件夹
model_path = "/root/autodl-tmp/DiffusionProbe-update-new/diffusion_probe/models/sac+logos+ava1-l14-linearMSE.pth"
device = "cuda" if torch.cuda.is_available() else "cpu"


##### 加载模型 #####
model = MLP(768)
state_dict = torch.load(model_path)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

clip_model, preprocess = clip.load("ViT-L/14", device=device)


##### 批量处理 #####
results = []

for filename in os.listdir(image_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        img_path = os.path.join(image_folder, filename)
        try:
            pil_image = Image.open(img_path).convert("RGB")
            image = preprocess(pil_image).unsqueeze(0).to(device)

            with torch.no_grad():
                image_features = clip_model.encode_image(image)
            
            im_emb_arr = normalized(image_features.cpu().numpy())
            prediction = model(torch.from_numpy(im_emb_arr).to(device).float())
            score = prediction.item()
            print(f"{filename}: {score:.4f}")
            results.append({"filename": filename, "score": score})

        except Exception as e:
            print(f"Error processing {filename}: {e}")


##### 可选：保存结果到JSON #####
import json
output_json = os.path.join(image_folder, "aesthetic_scores.json")
with open(output_json, "w") as f:
    json.dump(results, f, indent=4)

print(f"All results saved to {output_json}")
