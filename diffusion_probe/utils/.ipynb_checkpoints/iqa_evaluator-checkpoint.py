import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import pytorch_lightning as pl
from transformers import CLIPProcessor, CLIPModel

# 美学评分预测器模型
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

    def training_step(self, batch, batch_idx):
        x = batch[self.xcol]
        y = batch[self.ycol].reshape(-1, 1)
        x_hat = self.layers(x)
        loss = F.mse_loss(x_hat, y)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x = batch[self.xcol]
        y = batch[self.ycol].reshape(-1, 1)
        x_hat = self.layers(x)
        loss = F.mse_loss(x_hat, y)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer

def normalized(a, axis=-1, order=2):
    l2 = np.atleast_1d(np.linalg.norm(a, order, axis))
    l2[l2 == 0] = 1
    return a / np.expand_dims(l2, axis)

class ImageQualityEvaluator:
    def __init__(self, device="cpu"):
        # 初始化 CLIP 模型
        self.device = device
        self.clip_model = CLIPModel.from_pretrained("/root/autodl-tmp/DiffusionProbe-update-new/diffusion_probe/models/clip-vit-large-patch14").to(self.device)
        self.preprocess = CLIPProcessor.from_pretrained("/root/autodl-tmp/DiffusionProbe-update-new/diffusion_probe/models/clip-vit-large-patch14")
        
        # 初始化美学评分预测器
        self.aesthetic_model = MLP(768)  # CLIP embedding dim is 768 for CLIP ViT L 14
        model_path = "/root/autodl-tmp/DiffusionProbe-update-new/diffusion_probe/models/sac+logos+ava1-l14-linearMSE.pth"
        s = torch.load(model_path)
        self.aesthetic_model.load_state_dict(s)
        self.aesthetic_model.to(self.device)
        self.aesthetic_model.eval()
    
    def evaluate(self, image):
        # 将图像转换为 PIL 图像（如果不是）
        if not isinstance(image, Image.Image):
            if isinstance(image, torch.Tensor):
                image = transforms.ToPILImage()(image)
            else:
                image = Image.fromarray(np.array(image))
    
        # 预处理图像
        inputs = self.preprocess(images=image, return_tensors="pt").to(self.device)
    
        # 获取 CLIP 特征
        with torch.no_grad():
            image_features_output = self.clip_model.get_image_features(**inputs, return_dict=True)
            
            # 如果返回的是 BaseModelOutputWithPooling
            if hasattr(image_features_output, "pooler_output"):
                image_features = image_features_output.pooler_output  # [batch, feature_dim]
            elif hasattr(image_features_output, "last_hidden_state"):
                # 可选：使用 token-level 特征的平均
                image_features = image_features_output.last_hidden_state.mean(dim=1)
            else:
                image_features = image_features_output  # fallback
    
        # 归一化特征
        im_emb_arr = normalized(image_features.cpu().detach().numpy())
    
        # 预测美学分数
        with torch.no_grad():
            prediction = self.aesthetic_model(torch.from_numpy(im_emb_arr)
                                             .to(self.device)
                                             .type(torch.cuda.FloatTensor))
    
        return prediction.item()
