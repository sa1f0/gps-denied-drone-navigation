import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class University1652TrainDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        root_dir should point to: 'data/university1652/train'
        """
        self.drone_dir = os.path.join(root_dir, 'drone')
        self.sat_dir = os.path.join(root_dir, 'satellite')
        self.transform = transform
        
        # Load all building ID folders (e.g., '0001', '0002')
        # We filter out non-directories just in case there are hidden files
        self.building_ids = [d for d in sorted(os.listdir(self.drone_dir)) 
                             if os.path.isdir(os.path.join(self.drone_dir, d))]

    def __len__(self):
        return len(self.building_ids)

    def __getitem__(self, idx):
        # 1. Identify the Ground Truth Building
        pos_id = self.building_ids[idx]
        
        # 2. Load Anchor (Random Drone Image of the target building)
        drone_img_names = os.listdir(os.path.join(self.drone_dir, pos_id))
        selected_drone_name = random.choice(drone_img_names)
        drone_path = os.path.join(self.drone_dir, pos_id, selected_drone_name)
        anchor_img = Image.open(drone_path).convert('RGB')
        
        # 3. Load Positive (Matching Satellite Image)
        sat_img_names = os.listdir(os.path.join(self.sat_dir, pos_id))
        selected_sat_name = sat_img_names[0] # Usually only 1 sat image per folder
        pos_sat_path = os.path.join(self.sat_dir, pos_id, selected_sat_name)
        pos_img = Image.open(pos_sat_path).convert('RGB')
        
        # 4. Mine Negative (Random Incorrect Satellite Image)
        neg_id = random.choice(self.building_ids)
        while neg_id == pos_id:
            neg_id = random.choice(self.building_ids)
            
        neg_sat_names = os.listdir(os.path.join(self.sat_dir, neg_id))
        selected_neg_name = neg_sat_names[0]
        neg_sat_path = os.path.join(self.sat_dir, neg_id, selected_neg_name)
        neg_img = Image.open(neg_sat_path).convert('RGB')
        
        # 5. Apply Tensors and Normalization
        if self.transform:
            anchor_img = self.transform(anchor_img)
            pos_img = self.transform(pos_img)
            neg_img = self.transform(neg_img)
            
        return anchor_img, pos_img, neg_img

def get_transforms():
    """ Standard ResNet preprocessing pipeline """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        # ImageNet standardization parameters
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ==========================================
# Execution Test
# ==========================================
if __name__ == "__main__":
    # Point this strictly to the train folder
    TRAIN_DIR = './data/university1652/train' 
    
    # Instantiate the factory
    train_dataset = University1652TrainDataset(
        root_dir=TRAIN_DIR, 
        transform=get_transforms()
    )
    
    print(f"Total unique buildings loaded: {len(train_dataset)}")
    
    # Wrap it in the multithreaded DataLoader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=32, 
        shuffle=True, 
        num_workers=4, # Adjust based on your CPU cores
        drop_last=True
    )
    
    # Pull exactly one batch to prove the tensor math works
    for anchors, positives, negatives in train_loader:
        print(f"Anchor Tensor Shape: {anchors.shape}")
        print(f"Positive Tensor Shape: {positives.shape}")
        print(f"Negative Tensor Shape: {negatives.shape}")
        break # Exit after one batch