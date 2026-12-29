import os
import sys

# 1. The Windows DLL Fix
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 2. The Bulletproof Path Fix (Forces Python to see the current folder)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm 

from triplet_dataset import University1652TrainDataset, get_transforms
from pseudo_siamese import CrossViewGeoLocalizer


def train():
    # ==========================================
    # 1. Configuration & Hyperparameters
    # ==========================================
    TRAIN_DIR = './data/university1652/train'
    WEIGHTS_DIR = './weights'
    BATCH_SIZE = 32
    EPOCHS = 1
    LEARNING_RATE = 0.0001
    MARGIN = 1.0
    
    # Create weights directory if it doesn't exist
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    
    # Hardware routing
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ==========================================
    # 2. Initialization
    # ==========================================
    # Initialize the data factory
    dataset = University1652TrainDataset(root_dir=TRAIN_DIR, transform=get_transforms())
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, drop_last=True)
    
    # Initialize the network
    model = CrossViewGeoLocalizer(embedding_dim=512).to(device)
    
    # Initialize the Triplet Loss and the Adam Optimizer
    criterion = nn.TripletMarginLoss(margin=MARGIN, p=2)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ==========================================
    # 3. The Epoch Loop
    # ==========================================
    for epoch in range(EPOCHS):
        model.train() # CRITICAL: Turns on gradient tracking and BatchNorm updates
        running_loss = 0.0
        
        # Wrap the dataloader in tqdm for a visual progress bar
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, (anchors, positives, negatives) in progress_bar:
            
            # 1. Move the tensor matrices to the GPU VRAM
            anchors = anchors.to(device)
            positives = positives.to(device)
            negatives = negatives.to(device)
            
            # 2. Clear the calculus gradients from the previous batch
            optimizer.zero_grad()
            
            # 3. Forward Pass: Extract 512D unit vectors
            drone_embs, pos_sat_embs = model(anchors, positives)
            
            # We don't need the drone output again, just the negative satellite
            _, neg_sat_embs = model(anchors, negatives)
            
            # 4. Calculate the Triplet Loss
            loss = criterion(drone_embs, pos_sat_embs, neg_sat_embs)
            
            # 5. Backward Pass: Calculate the partial derivatives
            loss.backward()
            
            # 6. Optimizer Step: Adjust the ResNet weights
            optimizer.step()
            
            # Logging
            running_loss += loss.item()
            progress_bar.set_postfix({'Loss': f"{(running_loss / (batch_idx + 1)):.4f}"})
            
        # ==========================================
        # 4. Save the Model Weights
        # ==========================================
        # Save after every epoch so you can test different checkpoints later
        save_path = os.path.join(WEIGHTS_DIR, f"geo_model_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"Saved weights to {save_path}\n")

if __name__ == '__main__':
    # This prevents Windows from crashing when spawning multiple CPU workers
    # for the DataLoader.
    torch.multiprocessing.freeze_support() 
    train()