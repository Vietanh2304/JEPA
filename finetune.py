
import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from src.datasets.labeled_loader import make_labeled_loader
from src.helper import init_model
from src.transforms import make_transforms
from src.models.vision_transformer import vit_base
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(args):
    # Load Config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Pretrained Backbone
    logger.info(f"Loading pretrained model from {args.pretrained_path}")
    # Initialize model structure (ViT-B/16 matches RadJEPA)
    encoder = vit_base(img_size=[224], patch_size=14) 
    
    # Load weights
    checkpoint = torch.load(args.pretrained_path, map_location='cpu')
    # Filter out predictor weights, keep only encoder
    if 'encoder' in checkpoint:
        state_dict = checkpoint['encoder']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
        
    # Remove prefix if needed
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    encoder.load_state_dict(state_dict, strict=False)
    encoder.to(device)

    # 2. Add Linear Head (Linear Probing or Fine-tuning)
    # Freeze encoder if linear probing
    if args.linear_probe:
        for param in encoder.parameters():
            param.requires_grad = False
            
    class Classifier(nn.Module):
        def __init__(self, encoder, num_classes):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(encoder.embed_dim, num_classes)
            self.bn = nn.BatchNorm1d(encoder.embed_dim, affine=False, eps=1e-6)
            
        def forward(self, x):
            x = self.encoder(x)
            # Mean pooling over patches (standard for ViT)
            # x shape: [B, N, D] -> [B, D]
            x = x.mean(dim=1) 
            x = self.bn(x)
            x = self.head(x)
            return x
            
    model = Classifier(encoder, num_classes=args.num_classes)
    model.to(device)
    
    # 3. Data Loaders
    transform = make_transforms(
        crop_size=224,
        crop_scale=(0.8, 1.0), # Standard supervised crop
        color_jitter=0.0,      # X-ray usually implies grayscale simple
        gaussian_blur=False,
        horizontal_flip=True,
        color_distortion=False
    )
    
    train_loader, _ = make_labeled_loader(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        batch_size=config['data']['batch_size'],
        transform=transform,
        training=True
    )
    
    # 4. Optimizer & Loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=float(config['optimization']['lr']))
    
    # 5. Training Loop
    logger.info("Starting Fine-tuning...")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        acc = 100. * correct / total
        logger.info(f"Epoch {epoch+1}/{args.epochs} | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.2f}%")
        
        # Save checkpoint
        torch.save(model.state_dict(), f"finetuned_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/radjepa-vitb14.yaml')
    parser.add_argument('--pretrained_path', type=str, required=True, help='Path to .pth.tar checkpoint from pre-training')
    parser.add_argument('--train_csv', type=str, required=True, help='CSV with filename,label')
    parser.add_argument('--root_dir', type=str, required=True, help='Root image dir')
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--linear_probe', action='store_true', help='Freeze backbone, train only head')
    args = parser.parse_args()
    main(args)
