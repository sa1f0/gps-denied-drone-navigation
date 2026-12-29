import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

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
# 1. THE DATASET (Now returns Class IDs)
# ==========================================
class University1652ClassDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.drone_dir = os.path.join(root_dir, 'drone')
        self.sat_dir = os.path.join(root_dir, 'satellite')
        self.transform = transform
        
        self.building_ids = sorted([d for d in os.listdir(self.drone_dir) 
                                    if os.path.isdir(os.path.join(self.drone_dir, d))])

    def __len__(self):
        return len(self.building_ids)

    def __getitem__(self, idx):
        pos_id = self.building_ids[idx]
        class_label = idx # The network must guess this exact number (0 to 700)
        
        # Load random drone image
        drone_img_names = os.listdir(os.path.join(self.drone_dir, pos_id))
        drone_path = os.path.join(self.drone_dir, pos_id, random.choice(drone_img_names))
        drone_img = Image.open(drone_path).convert('RGB')
        
        # Load matching satellite image
        sat_img_names = os.listdir(os.path.join(self.sat_dir, pos_id))
        sat_path = os.path.join(self.sat_dir, pos_id, sat_img_names[0])
        sat_img = Image.open(sat_path).convert('RGB')
        
        if self.transform:
            drone_img = self.transform(drone_img)
            sat_img = self.transform(sat_img)
            
        return drone_img, sat_img, class_label

def get_transforms():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ==========================================
# 2. THE CLASSIFICATION ARCHITECTURE
# ==========================================
# ==========================================
# 2. THE CLASSIFICATION ARCHITECTURE (FROZEN)
# ==========================================
class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, num_classes=701, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        
        # 1. Load ImageNet Eyes
        self.drone_net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.sat_net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        # 2. THE NITRO BUTTON: Freeze the pre-trained backbone
        for param in self.drone_net.parameters():
            param.requires_grad = False
        for param in self.sat_net.parameters():
            param.requires_grad = False
            
        # 3. Bolt on our custom, trainable "Brain" 
        # (Because we define these AFTER freezing, PyTorch leaves them un-frozen!)
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x, is_satellite=False):
            # 1. Get the raw, powerful numbers from the ResNet
            if is_satellite:
                raw_emb = self.sat_net(x)
            else:
                raw_emb = self.drone_net(x)
                
            # 2. Feed the raw numbers directly to the classifier so it learns fast
            logits = self.classifier(raw_emb)      
            
            # 3. Normalize the vector for the FAISS database later
            emb = F.normalize(raw_emb, p=2, dim=1) 
            
            return emb, logits

# ==========================================
# 3. THE TRAINING ENGINE
# ==========================================
def train():
    TRAIN_DIR = './data/university1652/train' 
    WEIGHTS_DIR = './weights'
    BATCH_SIZE = 32
    # 10 epochs frozen + 40 epochs unfrozen = 50 total
    EPOCHS_FROZEN = 10
    EPOCHS_UNFROZEN = 40 
    
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    dataset = University1652ClassDataset(root_dir=TRAIN_DIR, transform=get_transforms())
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    model = CrossViewGeoLocalizer(num_classes=len(dataset.building_ids), embedding_dim=512).to(device)
    criterion = nn.CrossEntropyLoss()
    
    # ---------------------------------------------------------
    # STAGE 1: WARMUP (Train only the classifier)
    # ---------------------------------------------------------
    print("\n--- STAGE 1: WARMING UP CLASSIFIER (10 Epochs) ---")
    optimizer_stage1 = optim.Adam(model.classifier.parameters(), lr=0.003)
    
    for epoch in range(EPOCHS_FROZEN):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Warmup Epoch {epoch+1}/{EPOCHS_FROZEN}")
        
        for batch_idx, (drone_imgs, sat_imgs, labels) in progress_bar:
            drone_imgs, sat_imgs, labels = drone_imgs.to(device), sat_imgs.to(device), labels.to(device)
            optimizer_stage1.zero_grad()
            
            _, drone_logits = model(drone_imgs, is_satellite=False)
            _, sat_logits = model(sat_imgs, is_satellite=True)
            loss = criterion(drone_logits, labels) + criterion(sat_logits, labels)
            
            loss.backward()
            optimizer_stage1.step()
            running_loss += loss.item()
            progress_bar.set_postfix({'Loss': f"{(running_loss / (batch_idx + 1)):.4f}"})

    # ---------------------------------------------------------
    # STAGE 2: FINE-TUNING (Train everything)
    # ---------------------------------------------------------
    print("\n--- STAGE 2: FINE-TUNING BACKBONE (40 Epochs) ---")
    # Unfreeze the backbone
    for param in model.drone_net.parameters():
        param.requires_grad = True
    for param in model.sat_net.parameters():
        param.requires_grad = True
        
    # Drop the learning rate significantly so we don't wreck the ImageNet weights
    optimizer_stage2 = optim.Adam(model.parameters(), lr=0.0001)
    best_loss = float('inf')

    for epoch in range(EPOCHS_UNFROZEN):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Fine-Tune Epoch {epoch+1}/{EPOCHS_UNFROZEN}")
        
        for batch_idx, (drone_imgs, sat_imgs, labels) in progress_bar:
            drone_imgs, sat_imgs, labels = drone_imgs.to(device), sat_imgs.to(device), labels.to(device)
            optimizer_stage2.zero_grad()
            
            _, drone_logits = model(drone_imgs, is_satellite=False)
            _, sat_logits = model(sat_imgs, is_satellite=True)
            loss = criterion(drone_logits, labels) + criterion(sat_logits, labels)
            
            loss.backward()
            optimizer_stage2.step()
            running_loss += loss.item()
            progress_bar.set_postfix({'Loss': f"{(running_loss / (batch_idx + 1)):.4f}"})
            
        epoch_avg_loss = running_loss / len(dataloader)
        if epoch_avg_loss < best_loss:
            print(f"✅ Stage 2 Loss improved from {best_loss:.4f} to {epoch_avg_loss:.4f}. Saving best model...")
            best_loss = epoch_avg_loss
            save_path = os.path.join(WEIGHTS_DIR, "geo_model_classification_best.pth")
            torch.save(model.state_dict(), save_path)

if __name__ == '__main__':
    train()