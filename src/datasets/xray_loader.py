
import os
import glob
import logging
from typing import Optional, Callable, List, Tuple

import torch
import torch.utils.data
import torchvision.transforms.functional as F
from PIL import Image
import pydicom
import numpy as np

logger = logging.getLogger()

def make_xray_dataset(
    transform: Optional[Callable],
    batch_size: int,
    collator: Optional[Callable] = None,
    pin_mem: bool = True,
    num_workers: int = 8,
    world_size: int = 1,
    rank: int = 0,
    root_path: str = None,
    image_folder: str = None,
    training: bool = True,
    copy_data: bool = False, # Kept for API compatibility, might not be used
    drop_last: bool = True,
):
    dataset = XrayDataset(
        root=root_path,
        transform=transform,
        train=training
    )
    
    logger.info(f"X-ray dataset created with {len(dataset)} images.")
    
    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=training
    )
    
    data_loader = torch.utils.data.DataLoader(
        dataset,
        collate_fn=collator,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0)
    )
    logger.info('X-ray data loader created')
    
    return dataset, data_loader, dist_sampler

class XrayDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        train: bool = True,
        extensions: Tuple[str] = ('.dcm', '.png', '.jpg', '.jpeg', '.tiff')
    ):
        super().__init__()
        self.root = root
        self.transform = transform
        self.train = train
        self.samples = []
        
        if root and os.path.exists(root):
            self._find_images(root, extensions)
        else:
             logger.warning(f"Root path {root} does not exist or is empty.")

    def _find_images(self, dir_path, extensions):
        # Walk through directory and find all images
        for root, _, files in os.walk(dir_path):
            for file in files:
                if file.lower().endswith(extensions):
                    self.samples.append(os.path.join(root, file))
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        path = self.samples[index]
        
        try:
            img = self._load_image(path)
        except Exception as e:
            logger.warning(f"Failed to load image {path}: {e}")
            # Return a generic black image or skip? 
            # Better to error out or retry, but for simplicity here we assume dataset is clean roughly.
            # We'll return a black image of standard size 224x224 (dummy)
            img = Image.new('RGB', (224, 224))
            
        if self.transform is not None:
            img = self.transform(img)
            
        # Unsupervised learning: usually return (image, target) where target can be dummy
        return img, 0 

    def _load_image(self, path: str) -> Image.Image:
        if path.lower().endswith('.dcm'):
            ds = pydicom.dcmread(path)
            pixel_array = ds.pixel_array
            
            # Normalize to 0-255 for PIL
            if pixel_array.max() > pixel_array.min():
                pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255.0
            
            pixel_array = pixel_array.astype(np.uint8)
            img = Image.fromarray(pixel_array)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            return img
        else:
            # Standard image
            return Image.open(path).convert('RGB')
