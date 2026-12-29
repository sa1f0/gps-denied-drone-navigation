import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True' # The DLL fix

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import random
from tqdm import tqdm

# ==========================================
# 1. THE DATASET
# ==========================================
class University1652TrainDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.drone_dir = os.path.join(root_dir, 'drone')
        self.sat_dir = os.path.join(root_dir, 'satellite')
        self.transform = transform
        
        self.building_ids = [d for d in sorted(os.listdir(self.drone_dir)) 
                             if os.path.isdir(os.path.join(self.drone_dir, d))]

    def __len__(self):
        return len(self.building_ids)

    def __getitem__(self, idx):
        pos_id = self.building_ids[idx]
        
        # Load Anchor
        drone_img_names = os.listdir(os.path.join(self.drone_dir, pos_id))
        selected_drone_name = random.choice(drone_img_names)
        drone_path = os.path.join(self.drone_dir, pos_id, selected_drone_name)
        anchor_img = Image.open(drone_path).convert('RGB')
        
        # Load Positive
        sat_img_names = os.listdir(os.path.join(self.sat_dir, pos_id))
        selected_sat_name = sat_img_names[0] 
        pos_sat_path = os.path.join(self.sat_dir, pos_id, selected_sat_name)
        pos_img = Image.open(pos_sat_path).convert('RGB')
        
        # Load Negative
        neg_id = random.choice(self.building_ids)
        while neg_id == pos_id:
            neg_id = random.choice(self.building_ids)
            
        neg_sat_names = os.listdir(os.path.join(self.sat_dir, neg_id))
        selected_neg_name = neg_sat_names[0]
        neg_sat_path = os.path.join(self.sat_dir, neg_id, selected_neg_name)
        neg_img = Image.open(neg_sat_path).convert('RGB')
        
        if self.transform:
            anchor_img = self.transform(anchor_img)
            pos_img = self.transform(pos_img)
            neg_img = self.transform(neg_img)
            
        return anchor_img, pos_img, neg_img

def get_transforms():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ==========================================
# 2. THE MODEL
# ==========================================
class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        self.drone_net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        
        self.sat_net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)

    def forward(self, drone_img, sat_img=None):
        drone_emb = self.drone_net(drone_img)
        drone_emb = F.normalize(drone_emb, p=2, dim=1)
        
        if sat_img is not None:
            sat_emb = self.sat_net(sat_img)
            sat_emb = F.normalize(sat_emb, p=2, dim=1)
            return drone_emb, sat_emb
            
        return drone_emb

# ==========================================
# 3. THE TRAINING ENGINE
# ==========================================
def train():
    TRAIN_DIR = './data/university1652/train' 
    WEIGHTS_DIR = './weights'
    BATCH_SIZE = 32
    EPOCHS = 1000 # Set for the full overnight run!
    LEARNING_RATE = 0.0001
    MARGIN = 1.0
    
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    dataset = University1652TrainDataset(root_dir=TRAIN_DIR, transform=get_transforms())
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    
    model = CrossViewGeoLocalizer(embedding_dim=512).to(device)
    criterion = nn.TripletMarginLoss(margin=MARGIN, p=2)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_loss = float('inf') 

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, (anchors, positives, negatives) in progress_bar:
            
            # 1. Move to GPU
            anchors = anchors.to(device)
            positives = positives.to(device)
            negatives = negatives.to(device)
            
            # 2. Reset gradients
            optimizer.zero_grad()
            
            # 3. Forward Pass
            drone_embs, pos_sat_embs = model(anchors, positives)
            _, neg_sat_embs = model(anchors, negatives)
            
            # 4. Calculate Loss
            loss = criterion(drone_embs, pos_sat_embs, neg_sat_embs)
            
            # 5. Backprop & Step
            loss.backward()
            optimizer.step()
            
            # 6. Logging
            running_loss += loss.item()
            progress_bar.set_postfix({'Loss': f"{(running_loss / (batch_idx + 1)):.4f}"})
            
        # ==========================================
        # OVERNIGHT CHECKPOINT LOGIC
        # ==========================================
        epoch_avg_loss = running_loss / len(dataloader)
        
        if epoch_avg_loss < best_loss:
            print(f"\n✅ Loss improved from {best_loss:.4f} to {epoch_avg_loss:.4f}. Saving best model...")
            best_loss = epoch_avg_loss
            save_path = os.path.join(WEIGHTS_DIR, "geo_model_best.pth")
            torch.save(model.state_dict(), save_path)
        else:
            print(f"\n❌ Loss did not improve from {best_loss:.4f}.")

if __name__ == '__main__':
    train()