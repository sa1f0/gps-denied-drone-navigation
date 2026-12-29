import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

# 1. Rebuild the exact decapitated architecture
class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, num_classes=701, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        self.drone_net = models.resnet50(weights=None)
        self.sat_net = models.resnet50(weights=None) # Included for weight-loading parity
        
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        # HARDCODED for drone inference only to make the ONNX graph ultra-simple
        raw_emb = self.drone_net(x)
        emb = F.normalize(raw_emb, p=2, dim=1) 
        return emb

# 2. Load your golden weights
device = torch.device("cpu") # Export on CPU
model = CrossViewGeoLocalizer().to(device)
model.load_state_dict(torch.load('./weights/geo_model_classification_best.pth', map_location=device))
model.eval()

# 3. Create a dummy image to trace the math
dummy_input = torch.randn(1, 3, 256, 256).to(device)

# 4. Export the highly optimized ONNX engine
onnx_path = "./weights/drone_brain_optimized.onnx"
torch.onnx.export(
    model, 
    dummy_input, 
    onnx_path, 
    export_params=True,
    opset_version=11,          # Standard, stable opset
    do_constant_folding=True,  # Optimizes constant math nodes away
    input_names=['drone_image'],
    output_names=['geometry_vector']
)

print(f"✅ Neural Network frozen and compiled to: {onnx_path}")