
import torch
import yaml
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import numpy as np
from src.models.vision_transformer import vit_base
from src.transforms import make_transforms
from torchvision.utils import make_grid

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Model
    print("Loading model...")
    model = vit_base(img_size=[224], patch_size=14)
    model.to(device)

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"Loading weights from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        
        # Handle different checkpoint formats
        if 'encoder' in checkpoint:
            state_dict = checkpoint['encoder']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
            
        # Clean state dict keys
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"Model loaded. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
    else:
        print("WARNING: No checkpoint provided. Using random weights (for demo only).")

    model.eval()

    # 2. Prepare Data
    transform = make_transforms(
        crop_size=224,
        crop_scale=(0.8, 1.0),
        color_jitter=0.0,
        gaussian_blur=False,
        horizontal_flip=False,
        color_distortion=False
    )

    # Load 2 random images from dataset or use dummy data
    # Here we simulate loading
    images = []
    names = []
    
    # Try to find images in the provided dir
    import glob
    import os
    if args.image_dir:
        exts = ['*.jpg', '*.png', '*.jpeg', '*.dcm']
        found = []
        for ext in exts:
            found.extend(glob.glob(os.path.join(args.image_dir, '**', ext), recursive=True))
        
        # Pick top 4
        found = found[:4]
        
        for p in found:
            try:
                if p.endswith('.dcm'):
                    import pydicom
                    ds = pydicom.dcmread(p)
                    arr = ds.pixel_array
                    if arr.max() > arr.min():
                         arr = (arr - arr.min()) / (arr.max() - arr.min()) * 255.0
                    img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
                else:
                    img = Image.open(p).convert("RGB")
                
                images.append(transform(img))
                names.append(os.path.basename(p))
            except:
                pass
    
    if len(images) == 0:
        print("No images found or provided. Using dummy noise images.")
        images = [torch.randn(3, 224, 224) for _ in range(4)]
        names = [f"Img_{i}" for i in range(4)]

    batch = torch.stack(images).to(device) # [B, 3, 224, 224]

    # 3. Run Inference (Get Embeddings)
    with torch.no_grad():
        # Encoder returns [B, N, D] (Batch, Num_Patches, Dim)
        features = model(batch)
        # Average pooling to get global image representation [B, D]
        cls_tokens = features.mean(dim=1)

    print(f"\nResult: Processed {len(images)} images.")
    print(f"Feature shape per image: {cls_tokens.shape[1]}")
    
    # 4. Compute Similarity (Dot Product)
    # Normalize features
    cls_tokens = torch.nn.functional.normalize(cls_tokens, dim=1)
    
    # Similarity matrix [B, B]
    sim_matrix = (cls_tokens @ cls_tokens.T).cpu().numpy()

    print("\nCosine Similarity Matrix between images:")
    print(sim_matrix)

    # 5. Visualize
    if args.plot:
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        
        # Plot Images
        grid_img = make_grid(batch.cpu(), nrow=2, normalize=True)
        ax[0].imshow(grid_img.permute(1, 2, 0))
        ax[0].set_title("Input Images")
        ax[0].axis('off')
        
        # Plot Similarity
        sns.heatmap(sim_matrix, annot=True, xticklabels=names, yticklabels=names, ax=ax[1], cmap="viridis")
        ax[1].set_title("Feature Similarity")
        
        plt.tight_layout()
        save_path = "radjepa_demo_result.png"
        plt.savefig(save_path)
        print(f"\nVisualization saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo RadJEPA Embeddings")
    parser.add_argument('--checkpoint', type=str, help='Path to .pth.tar model checkpoint')
    parser.add_argument('--image_dir', type=str, help='Directory containing some test images')
    parser.add_argument('--plot', action='store_true', help='Save visualization plot')
    args = parser.parse_args()
    main(args)
