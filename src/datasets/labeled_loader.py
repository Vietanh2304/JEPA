
import os
import csv
import logging
from typing import Optional, Callable, List, Tuple, Dict

import torch
import torch.utils.data
from PIL import Image
import pydicom
import numpy as np

logger = logging.getLogger()

class LabeledXrayDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        csv_file: str,
        root_dir: str,
        transform: Optional[Callable] = None,
        delimiter: str = ',',
    ):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
                               Format expected: path/to/image.dcm, label_index
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        with open(csv_file, 'r') as f:
            reader = csv.reader(f, delimiter=delimiter)
            # Assuming header exists; if not, user might need to adjust or we can auto-detect
            # strict format: filename, label (int)
            for row in reader:
                if len(row) >= 2:
                    try:
                        # skip header if label is not int
                        label = int(row[1])
                        self.samples.append((row[0], label))
                    except ValueError:
                        continue 
        
        logger.info(f"Loaded {len(self.samples)} labeled samples from {csv_file}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, target = self.samples[index]
        full_path = os.path.join(self.root_dir, img_path)
        
        try:
            img = self._load_image(full_path)
        except Exception as e:
            logger.warning(f"Failed to load image {full_path}: {e}")
            img = Image.new('RGB', (224, 224))
            
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target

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

def make_labeled_loader(
    csv_file,
    root_dir,
    batch_size,
    transform=None,
    num_workers=8,
    world_size=1,
    rank=0,
    training=True
):
    dataset = LabeledXrayDataset(
        csv_file=csv_file,
        root_dir=root_dir,
        transform=transform
    )
    
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=training
    ) if world_size > 1 else None
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None and training),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return loader, sampler
