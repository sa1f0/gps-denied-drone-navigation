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
# 1. THE DATASET
# ==========================================
class University1652ClassDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.drone_dir = os.path.join(root_dir, 'drone')
        self.sat_dir = os.path.join(root_dir, 'satellite')
        self.transform = transform
        
        # 1. Get all valid folders
        self.building_ids = sorted([d for d in os.listdir(self.drone_dir) 
                                    if os.path.isdir(os.path.join(self.drone_dir, d))])
        
        # 2. Map EVERY SINGLE drone image to its building ID
        self.all_drone_images = []
        for class_idx, b_id in enumerate(self.building_ids):
            drone_folder = os.path.join(self.drone_dir, b_id)
            for img_name in os.listdir(drone_folder):
                if img_name.endswith(('.jpg', '.jpeg', '.png')):
                    self.all_drone_images.append({
                        'drone_path': os.path.join(drone_folder, img_name),
                        'b_id': b_id,
                        'class_label': class_idx
                    })

    def __len__(self):
        # Now the length is 37,000+ instead of 700!
        return len(self.all_drone_images)

    def __getitem__(self, idx):
        # Grab the exact drone image for this step
        item = self.all_drone_images[idx]
        b_id = item['b_id']
        class_label = item['class_label']
        
        drone_img = Image.open(item['drone_path']).convert('RGB')
        
        # The satellite will always be 1 image, so we just grab it to match
        sat_folder = os.path.join(self.sat_dir, b_id)
        sat_img_names = [f for f in os.listdir(sat_folder) if f.endswith(('.jpg', '.png'))]
        sat_path = os.path.join(sat_folder, sat_img_names[0])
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
# 2. THE ARCHITECTURE
# ==========================================
class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, num_classes=701, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        self.drone_net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.sat_net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x, is_satellite=False):
        if is_satellite:
            raw_emb = self.sat_net(x)
        else:
            raw_emb = self.drone_net(x)
            
        logits = self.classifier(raw_emb)      
        emb = F.normalize(raw_emb, p=2, dim=1) 
        return emb, logits

# ==========================================
# 3. THE TWO-STAGE ENGINE
# ==========================================
def train():
    TRAIN_DIR = './data/university1652/train' 
    WEIGHTS_DIR = './weights'
    BATCH_SIZE = 32
    
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Two-Stage Burn on: {device}")

    dataset = University1652ClassDataset(root_dir=TRAIN_DIR, transform=get_transforms())
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    model = CrossViewGeoLocalizer(num_classes=len(dataset.building_ids), embedding_dim=512).to(device)
    criterion = nn.CrossEntropyLoss()

    # ---------------------------------------------------------
    # STAGE 1: WARMUP (10 Epochs - Frozen Backbone)
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print(" STAGE 1: WARMING UP CLASSIFIER (10 Epochs)")
    print("="*50)
    
    for param in model.drone_net.parameters():
        param.requires_grad = False
    for param in model.sat_net.parameters():
        param.requires_grad = False

    optimizer_stage1 = optim.Adam(model.classifier.parameters(), lr=0.003)
    
    for epoch in range(10):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Warmup Epoch {epoch+1}/10")
        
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
    # STAGE 2: FINE-TUNING (50 Epochs - Unfrozen Backbone)
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print(" STAGE 2: FINE-TUNING GEOMETRY (50 Epochs)")
    print("="*50)
    
    for param in model.drone_net.parameters():
        param.requires_grad = True
    for param in model.sat_net.parameters():
        param.requires_grad = True

    # Aggressively low learning rate to safely bend the ImageNet weights
    optimizer_stage2 = optim.Adam(model.parameters(), lr=0.0001)
    best_loss = float('inf')

    for epoch in range(50):
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Fine-Tune Epoch {epoch+1}/50")
        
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
            print(f"✅ Loss dropped to {epoch_avg_loss:.4f}. Saving sharpest weights...")
            best_loss = epoch_avg_loss
            # Overwrites the old weights with the true geometric ones
            save_path = os.path.join(WEIGHTS_DIR, "geo_model_classification_best.pth")
            torch.save(model.state_dict(), save_path)

if __name__ == '__main__':
    train()