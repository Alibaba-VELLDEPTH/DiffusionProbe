"""CLIP score computation utilities."""

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import Union
from pathlib import Path


class CLIPScorer:
    """CLIP score calculator for image-text similarity.

    Args:
        model_path: Path to CLIP model (local or HuggingFace)
        device: Device to run model on
    """

    def __init__(self, model_path: str = "openai/clip-vit-large-patch14", device: str = "cuda"):
        self.device = device

        # Load model and processor
        try:
            self.model = CLIPModel.from_pretrained(model_path).to(device)
            self.processor = CLIPProcessor.from_pretrained(model_path)
            print(f"Loaded CLIP model from {model_path}")
        except Exception as e:
            print(f"Failed to load from {model_path}, trying HuggingFace...")
            self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    def compute_score(self, image: Union[str, Path, Image.Image], prompt: str) -> float:
        """Compute CLIP score (cosine similarity) between image and text.

        Args:
            image: Image path or PIL Image
            prompt: Text prompt

        Returns:
            CLIP similarity score
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert('RGB')

        # Ensure prompt is string
        if not isinstance(prompt, str):
            prompt = str(prompt)

        # Process inputs
        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**inputs)
            image_features = outputs.image_embeds
            text_features = outputs.text_embeds

            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Compute cosine similarity
            similarity = (image_features @ text_features.T).item()

        return similarity

    def save_model(self, save_path: str):
        """Save model and processor to local path.

        Args:
            save_path: Directory to save model
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.processor.save_pretrained(save_path)
        print(f"Saved CLIP model to {save_path}")
