
import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from src.datasets.nih_loader import make_nih_loader, NIH_LABELS
from src.forms.vision_transformer import vit_base
import logging
from src.transforms import make_transforms
from sklearn.metrics import roc_auc_score
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main(args):
    # Load Config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Pretrained Backbone
    logger.info(f"Loading pretrained model from {args.pretrained_path}")
    
    # Import locally to avoid circular dependencies or path issues if moved
    from src.models.vision_transformer import vit_base
    encoder = vit_base(img_size=[224], patch_size=14) 
    
    # Load weights
    checkpoint = torch.load(args.pretrained_path, map_location='cpu')
    if 'encoder' in checkpoint:
        state_dict = checkpoint['encoder']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
        
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    encoder.load_state_dict(state_dict, strict=False)
    encoder.to(device)

    # Freeze if Linear Probe
    if args.linear_probe:
        logger.info("Freezing backbone (Linear Probe)...")
        for param in encoder.parameters():
            param.requires_grad = False


    # 2. Add Multi-label Head
    class MultiLabelClassifier(nn.Module):
        def __init__(self, encoder, num_classes):
            super().__init__()
            self.encoder = encoder
            self.head = nn.Linear(encoder.embed_dim, num_classes)
            self.bn = nn.BatchNorm1d(encoder.embed_dim, affine=False, eps=1e-6)
            
        def forward(self, x):
            x = self.encoder(x)
            x = x.mean(dim=1) 
            x = self.bn(x)
            x = self.head(x)
            return x
            
    num_classes = len(NIH_LABELS)
    model = MultiLabelClassifier(encoder, num_classes=num_classes)
    model.to(device)
    
    # 3. Data Loaders
    transform = make_transforms(
        crop_size=224,
        crop_scale=(0.8, 1.0),
        color_jitter=0.0,
        gaussian_blur=False,
        horizontal_flip=True,
        color_distortion=False
    )
    
    train_loader, _ = make_nih_loader(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        batch_size=config['data']['batch_size'],
        transform=transform,
        training=True
    )
    
    # 4. Optimizer & Loss (BCEWithLogitsLoss for Multi-label)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=float(config['optimization']['lr']))
    
    # 5. Training Loop
    logger.info(f"Starting NIH Fine-tuning for {num_classes} classes...")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels) # Labels are float multi-hot
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss/len(train_loader)
        
        # Calculate AUC (approx on train or add val loader properly later)
        # For simplicity here, just log loss. In real eval, we need val set.
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Epoch {epoch+1}/{args.epochs} | Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")
        
        torch.save(model.state_dict(), f"nih_finetuned_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/radjepa-vitb14.yaml')
    parser.add_argument('--pretrained_path', type=str, required=True, help='Path to .pth.tar checkpoint')
    parser.add_argument('--train_csv', type=str, required=True, help='Path to Data_Entry_2017.csv')
    parser.add_argument('--root_dir', type=str, required=True, help='Folder containing standard images')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--linear_probe', action='store_true', help='Train only head')
    args = parser.parse_args()
    main(args)
