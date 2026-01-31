
import os
import csv
import logging
from typing import Optional, Callable, List, Tuple, Dict

import torch
import torch.utils.data
from PIL import Image
import numpy as np

logger = logging.getLogger()

NIH_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia',
    'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
]

class NIHXrayDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        csv_file: str,
        root_dir: str,
        transform: Optional[Callable] = None,
        delimiter: str = ',',
    ):
        """
        Args:
            csv_file (string): Path to Data_Entry_2017.csv.
            root_dir (string): Directory with all the images (unzipped).
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        # Create map from label to index
        self.label_map = {label: i for i, label in enumerate(NIH_LABELS)}
        
        with open(csv_file, 'r') as f:
            reader = csv.reader(f, delimiter=delimiter)
            next(reader) # Skip header (Image Index, Finding Labels, ...)
            
            for row in reader:
                img_name = row[0]
                findings = row[1]
                
                # Create multi-hot vector
                label_vec = np.zeros(len(NIH_LABELS), dtype=np.float32)
                
                if findings == "No Finding":
                    pass # All zeros
                else:
                    for label in findings.split('|'):
                        if label in self.label_map:
                            label_vec[self.label_map[label]] = 1.0
                
                self.samples.append((img_name, label_vec))
        
        logger.info(f"Loaded {len(self.samples)} NIH samples from {csv_file}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        img_name, target = self.samples[index]
        
        # Images might be in root_dir directly or in subfolders (images/001/...) depending on how user unzipped.
        # We assume they are in root_dir or we search? 
        # Standard NIH unzips to 'images/'. 
        full_path = os.path.join(self.root_dir, img_name)
        
        try:
            img = Image.open(full_path).convert('RGB')
        except Exception as e:
            # Try searching recursively if simple path fails (common issue with NIH split zips)
            # This is slow if done every time, but helpful for first run debugging.
            # Ideally user should flatten.
            logger.warning(f"Failed to load {full_path}, trying recursive search not implemented for speed. Error: {e}")
            img = Image.new('RGB', (224, 224))
            
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target

def make_nih_loader(
    csv_file,
    root_dir,
    batch_size,
    transform=None,
    num_workers=8,
    world_size=1,
    rank=0,
    training=True
):
    dataset = NIHXrayDataset(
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
