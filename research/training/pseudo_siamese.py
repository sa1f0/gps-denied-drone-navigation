import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        
        # 1. Drone Branch (Anchor)
        # We load a pre-trained ResNet18 to give the model a massive head start on feature extraction
        self.drone_net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Replace the 1000-class ImageNet head with our 512-dimensional embedding layer
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        
        # 2. Satellite Branch (Positive / Negative)
        # Entirely separate weights from the drone network
        self.sat_net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)

    def forward(self, drone_img, sat_img=None):
        """
        During training, we pass both images.
        During deployment, we only pass the drone image.
        """
        # Extract features for the drone image
        drone_emb = self.drone_net(drone_img)
        # CRITICAL: L2 Normalization forces the vector onto a unit hypersphere
        drone_emb = F.normalize(drone_emb, p=2, dim=1)
        
        # If a satellite image is provided (Training / Validation phase)
        if sat_img is not None:
            sat_emb = self.sat_net(sat_img)
            sat_emb = F.normalize(sat_emb, p=2, dim=1)
            return drone_emb, sat_emb
            
        # If no satellite image is provided (Live drone deployment)
        return drone_emb

# ==========================================
# Execution Test
# ==========================================
if __name__ == "__main__":
    # Simulate a batch of 4 drone and satellite images
    dummy_drone_batch = torch.randn(4, 3, 256, 256)
    dummy_sat_batch = torch.randn(4, 3, 256, 256)
    
    model = CrossViewGeoLocalizer(embedding_dim=512)
    
    # Test the forward pass
    drone_out, sat_out = model(dummy_drone_batch, dummy_sat_batch)
    
    print(f"Drone Output Shape: {drone_out.shape}")  # Should be [4, 512]
    print(f"Satellite Output Shape: {sat_out.shape}") # Should be [4, 512]