import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import faiss
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from pseudo_siamese import CrossViewGeoLocalizer

# ==========================================
# 1. Evaluation Data Factory
# ==========================================
class EvalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # Scan the directory. Folders are the Ground Truth IDs (e.g., '0001')
        valid_folders = [d for d in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, d))]
        
        for folder_id in valid_folders:
            folder_path = os.path.join(root_dir, folder_id)
            for img_name in os.listdir(folder_path):
                if img_name.endswith('.jpg') or img_name.endswith('.png'):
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
# 2. Vector Extraction Logic
# ==========================================
def extract_features(model, dataloader, device, is_satellite=False):
    model.eval() # CRITICAL: Turns off Dropout, freezes BatchNorm
    embeddings = []
    labels = []
    
    with torch.no_grad(): # Disable calculus to save massive amounts of RAM
        for imgs, batch_labels in tqdm(dataloader, desc="Extracting Vectors"):
            imgs = imgs.to(device)
            
            # Route the image to the correct unshared weights
            if is_satellite:
                emb = model.sat_net(imgs)
            else:
                emb = model.drone_net(imgs)
                
            # Force the vectors onto the unit hypersphere
            emb = F.normalize(emb, p=2, dim=1)
            
            # Move back to CPU and convert to numpy for FAISS
            embeddings.append(emb.cpu().numpy())
            labels.extend(batch_labels)
            
    # Stack the list of arrays into one massive matrix
    embeddings = np.vstack(embeddings).astype('float32')
    return embeddings, np.array(labels)

# ==========================================
# 3. Main Evaluation Loop
# ==========================================
def evaluate():
    # File Paths based on your screenshot
    GALLERY_DIR = './geolocalization/gallery_satellite'
    QUERY_DIR = './geolocalization/query_drone'
    WEIGHTS_PATH = './weights/geo_model_epoch_1.pth' # Testing the 1-epoch smoke test
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}")
    
    # 1. Load the Model and Inject the Saved Weights
    model = CrossViewGeoLocalizer(embedding_dim=512).to(device)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    print("Successfully loaded weights.")
    
    # 2. Prepare DataLoaders
    transform = get_transforms()
    gallery_dataset = EvalDataset(GALLERY_DIR, transform=transform)
    query_dataset = EvalDataset(QUERY_DIR, transform=transform)
    
    gallery_loader = DataLoader(gallery_dataset, batch_size=64, shuffle=False, num_workers=4)
    query_loader = DataLoader(query_dataset, batch_size=64, shuffle=False, num_workers=4)
    
    # 3. Extract the Matrices
    print("\n--- Building Satellite Map (Gallery) ---")
    gallery_embs, gallery_labels = extract_features(model, gallery_loader, device, is_satellite=True)
    
    print("\n--- Processing Drone Cameras (Queries) ---")
    query_embs, query_labels = extract_features(model, query_loader, device, is_satellite=False)
    
    # 4. The FAISS Vector Search
    print("\n--- Running FAISS Similarity Search ---")
    # IndexFlatIP calculates Inner Product (which equals Cosine Similarity since vectors are L2 normalized)
    index = faiss.IndexFlatIP(512) 
    index.add(gallery_embs)
    
    # Search the top 10 closest satellite images for every single drone image simultaneously
    distances, top_k_indices = index.search(query_embs, k=10)
    
    # 5. Calculate Recall@K
    k_values = [1, 5, 10]
    recalls = {k: 0 for k in k_values}
    
    for i, query_label in enumerate(query_labels):
        # Translate the raw index numbers back into building IDs
        retrieved_labels = gallery_labels[top_k_indices[i]]
        
        for k in k_values:
            # If the true building ID is anywhere in the top K predictions, it's a hit
            if query_label in retrieved_labels[:k]:
                recalls[k] += 1
                
    # Print Results
    print("\n" + "="*30)
    print("      Recall@K Results")
    print("="*30)
    total_queries = len(query_labels)
    for k in k_values:
        percentage = (recalls[k] / total_queries) * 100
        print(f"Recall@{k:02d}: {percentage:.2f}%")
    print("="*30)

if __name__ == '__main__':
    torch.multiprocessing.freeze_support()
    evaluate()