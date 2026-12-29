import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import faiss
from tqdm import tqdm

# ==========================================
# 1. THE ARCHITECTURE (Matches Training Exactly)
# ==========================================
class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, num_classes=701, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        # We set weights=None because we are loading your custom trained weights
        self.drone_net = models.resnet50(weights=None)
        self.sat_net = models.resnet50(weights=None)
        
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x, is_satellite=False):
        if is_satellite:
            raw_emb = self.sat_net(x)
        else:
            raw_emb = self.drone_net(x)
            
        # We only care about the normalized 512D geometry vector for FAISS
        # We don't even need to calculate the classifier logits during inference!
        emb = F.normalize(raw_emb, p=2, dim=1) 
        return emb

# ==========================================
# 2. EVALUATION DATASET
# ==========================================
class EvalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        valid_folders = [d for d in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, d))]
        for folder_id in valid_folders:
            folder_path = os.path.join(root_dir, folder_id)
            for img_name in os.listdir(folder_path):
                # Kept your .jpeg fix from earlier!
                if img_name.endswith(('.jpg', '.jpeg', '.png')):
                    self.image_paths.append(os.path.join(folder_path, img_name))
                    self.labels.append(folder_id)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

def get_transforms():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ==========================================
# 3. VECTOR EXTRACTION
# ==========================================
def extract_features(model, dataloader, device, is_satellite=False):
    model.eval()
    embeddings = []
    labels = []
    with torch.no_grad():
        for imgs, batch_labels in tqdm(dataloader, desc="Extracting Vectors"):
            imgs = imgs.to(device)
            # Pass the is_satellite flag so the model knows which "eyes" to use
            emb = model(imgs, is_satellite=is_satellite)
            embeddings.append(emb.cpu().numpy())
            labels.extend(batch_labels)
    return np.vstack(embeddings).astype('float32'), np.array(labels)

# ==========================================
# 4. MAIN EVALUATION LOOP
# ==========================================
def evaluate():
    GALLERY_DIR = './data/university1652/test/gallery_satellite'
    QUERY_DIR = './data/university1652/test/query_drone'
    WEIGHTS_PATH = './weights/geo_model_classification_best.pth' 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}")
    
    # Initialize the model with the exact parameters from training
    model = CrossViewGeoLocalizer(num_classes=701, embedding_dim=512).to(device)
    
    # Added weights_only=True to silence that annoying PyTorch warning you got earlier
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    print("Successfully loaded CLASSIFICATION weights.")
    
    transform = get_transforms()
    gallery_dataset = EvalDataset(GALLERY_DIR, transform=transform)
    query_dataset = EvalDataset(QUERY_DIR, transform=transform)
    
    gallery_loader = DataLoader(gallery_dataset, batch_size=64, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    print("\n--- Building Satellite Map (Gallery) ---")
    gallery_embs, gallery_labels = extract_features(model, gallery_loader, device, is_satellite=True)
    
    print("\n--- Processing Drone Cameras (Queries) ---")
    query_embs, query_labels = extract_features(model, query_loader, device, is_satellite=False)

    
    # ADD THESE TWO LINES
    print(f"Sample Gallery Labels: {gallery_labels[:5]}")
    print(f"Sample Query Labels: {query_labels[:5]}")
    print("\n--- Running FAISS Similarity Search ---")
    index = faiss.IndexFlatIP(512) 
    index.add(gallery_embs)
    
    distances, top_k_indices = index.search(query_embs, k=10)
    
    k_values = [1, 5, 10]
    recalls = {k: 0 for k in k_values}
    
    for i, query_label in enumerate(query_labels):
        retrieved_labels = gallery_labels[top_k_indices[i]]
        for k in k_values:
            if query_label in retrieved_labels[:k]:
                recalls[k] += 1
                
    print("\n" + "="*30)
    print("      Recall@K Results")
    print("="*30)
    total_queries = len(query_labels)
    for k in k_values:
        percentage = (recalls[k] / total_queries) * 100
        print(f"Recall@{k:02d}: {percentage:.2f}%")
    print("="*30)

if __name__ == '__main__':
    evaluate()