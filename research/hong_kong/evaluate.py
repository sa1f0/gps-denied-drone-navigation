import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image, ImageOps
import numpy as np
import faiss
import matplotlib.pyplot as plt
import random

# ==========================================
# 1. THE ARCHITECTURE
# ==========================================
class CrossViewGeoLocalizer(nn.Module):
    def __init__(self, num_classes=701, embedding_dim=512):
        super(CrossViewGeoLocalizer, self).__init__()
        self.drone_net = models.resnet50(weights=None)
        self.sat_net = models.resnet50(weights=None)
        
        self.drone_net.fc = nn.Linear(self.drone_net.fc.in_features, embedding_dim)
        self.sat_net.fc = nn.Linear(self.sat_net.fc.in_features, embedding_dim)
        
        # RESTORED: This matches your training script so load_state_dict doesn't crash
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x, is_satellite=False):
        raw_emb = self.sat_net(x) if is_satellite else self.drone_net(x)
        emb = F.normalize(raw_emb, p=2, dim=1) 
        return emb # We ignore the classifier during evaluation

def get_transforms():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ==========================================
# 2. VISUALIZATION ENGINE FOR IEEE PAPER
# ==========================================
def generate_academic_figure(results_data, output_filename="output/qualitative_results.png"):
    """Generates a 300 DPI publication-ready figure of retrieval results."""
    print(f"\nGenerating Academic Figure: {output_filename}...")
    
    # Selective sampling: Up to 3 correct, 1 incorrect
    correct_cases = [d for d in results_data if d['is_correct']]
    incorrect_cases = [d for d in results_data if not d['is_correct']]
    
    num_correct = min(3, len(correct_cases))
    num_incorrect = min(4 - num_correct, len(incorrect_cases))
    
    samples = random.sample(correct_cases, num_correct) + random.sample(incorrect_cases, num_incorrect)
    random.shuffle(samples)
    
    # Clean, tight layout now that the text is gone
    fig, axes = plt.subplots(nrows=len(samples), ncols=2, figsize=(6, 3.0 * len(samples)))
    fig.suptitle("Qualitative Cross-View Retrieval Results", fontsize=14, fontweight='bold')

    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, data in enumerate(samples):
        query_img = Image.open(data['query_path']).convert('RGB')
        pred_img = Image.open(data['pred_path']).convert('RGB')
        
        border_color = 'green' if data['is_correct'] else 'red'
        pred_img_with_border = ImageOps.expand(pred_img, border=15, fill=border_color)

        # Plot Query (Drone)
        ax_q = axes[i, 0]
        ax_q.imshow(query_img)
        ax_q.axis('off')
        if i == 0:
            ax_q.set_title("UAV Query (Input)", fontsize=12)

        # Plot Prediction (Satellite)
        ax_p = axes[i, 1]
        ax_p.imshow(pred_img_with_border)
        ax_p.axis('off')
        if i == 0:
            ax_p.set_title("Top-1 Retrieved Satellite Map", fontsize=12)
            
        # ALL TEXT HAS BEEN COMPLETELY REMOVED HERE

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print("Figure saved successfully! Insert this into your Word document.")

# ==========================================
# 3. THE EVALUATION ENGINE
# ==========================================
def run_hong_kong_test():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    WEIGHTS_PATH = './weights/geo_model_classification_best.pth'
    HK_DIR = './data/hong_kong'
    
    # 1. Load the Brain
    print(f"Loading trained weights from {WEIGHTS_PATH}...")
    model = CrossViewGeoLocalizer(num_classes=701, embedding_dim=512).to(DEVICE)
    
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    transform = get_transforms()
    
    # 2. Build the FAISS Satellite Database
    print("\nMapping Satellite Ground Truths into FAISS...")
    sat_dir = os.path.join(HK_DIR, 'images', 'satelite')
    gallery_embs = []
    gallery_names = []
    gallery_paths = {} 
    
    with torch.no_grad():
        for loc_name in sorted(os.listdir(sat_dir)):
            loc_path = os.path.join(sat_dir, loc_name)
            if os.path.isdir(loc_path):
                img_name = os.listdir(loc_path)[0] 
                img_path = os.path.join(loc_path, img_name)
                
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img).unsqueeze(0).to(DEVICE)
                
                emb = model(img_tensor, is_satellite=True)
                gallery_embs.append(emb.cpu().numpy().flatten())
                gallery_names.append(loc_name)
                gallery_paths[loc_name] = img_path
                
    gallery_embs = np.array(gallery_embs, dtype=np.float32)
    index = faiss.IndexFlatIP(512)
    index.add(gallery_embs)
    print(f"Loaded {index.ntotal} locations into FAISS database.")

    # 3. Execute the Drone Queries
    print("\nExecuting Drone Queries...")
    drone_dir = os.path.join(HK_DIR, 'images', 'drone perspective')
    
    total_queries = 0
    correct_matches = 0
    visualization_data = [] 
    
    with torch.no_grad():
        for ground_truth_loc in sorted(os.listdir(drone_dir)):
            loc_path = os.path.join(drone_dir, ground_truth_loc)
            if os.path.isdir(loc_path):
                for img_name in os.listdir(loc_path):
                    if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        continue
                        
                    img_path = os.path.join(loc_path, img_name)
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
                    
                    query_emb = model(img_tensor, is_satellite=False).cpu().numpy().astype(np.float32)
                    distances, indices = index.search(query_emb, k=1)
                    
                    predicted_loc = gallery_names[indices[0][0]]
                    total_queries += 1
                    is_correct = (predicted_loc == ground_truth_loc)
                    
                    if is_correct:
                        correct_matches += 1
                        status = "✅ PASS"
                    else:
                        status = "❌ FAIL"
                        
                    print(f"[{status}] Query: {ground_truth_loc} | Predicted: {predicted_loc}")
                        
                    visualization_data.append({
                        'query_path': img_path,
                        'pred_path': gallery_paths[predicted_loc],
                        'pred_name': predicted_loc,
                        'is_correct': is_correct
                    })

    accuracy = (correct_matches / total_queries) * 100
    print(f"\n======================================")
    print(f" HK DEPLOYMENT TEST COMPLETE")
    print(f" Total Drone Shots: {total_queries}")
    print(f" Successful Geolocation Matches: {correct_matches}")
    print(f" System Accuracy: {accuracy:.2f}%")
    print(f"======================================")
    
    # 4. Trigger the visualization builder
    if visualization_data:
        generate_academic_figure(visualization_data)

if __name__ == '__main__':
    run_hong_kong_test()