import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import torch.nn as nn
from torchvision import models
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def load_image(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = preprocess(img)
    tensor = tensor.unsqueeze(0)
    return tensor

image_path = "images/2002.png"
image_path = "images/2026.png" 
tensor = load_image(image_path)

print("Image loaded successfully!")
print(f"Tensor shape : {tensor.shape}")
print(f"Pixel range  : {tensor.min():.2f} to {tensor.max():.2f}")

img = Image.open(image_path).convert("RGB").resize((224, 224))
plt.imshow(img)
plt.title("Your loaded image (224x224)")
plt.axis("off")
plt.show()

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
def get_image_paths(folder_path):
   
    print(f"Looking for folder: '{folder_path}'")
    print(f"Current directory : {os.getcwd()}")
    print(f"Items here        : {os.listdir('.')}")

    if not os.path.isdir(folder_path):
        print(f"Folder not found: '{folder_path}'")
        return []    
    paths = []
    for filename in os.listdir(folder_path):
        ext = os.path.splitext(filename)[1].lower()
        if ext in SUPPORTED_EXT:
            full_path = os.path.join(folder_path, filename)
            paths.append(full_path)

    paths = sorted(paths)
    print(f"Found {len(paths)} image(s) in '{folder_path}'")
    return paths

def load_dataset(folder_path):
   
    paths = get_image_paths(folder_path)

    if len(paths) == 0:        
        print("No images found. Check your folder name.")
        return {}

    dataset = {}
    for path in paths:
        filename = os.path.basename(path)
        tensor = load_image(path)
        dataset[filename] = tensor
        print(f"  Loaded: {filename} → shape {tensor.shape}")

    return dataset
    print("--- Loading dataset images ---")
dataset_images = load_dataset("images")

print(f"\nTotal images loaded: {len(dataset_images)}")
print(f"Image names: {list(dataset_images.keys())}")

import torch.nn as nn
from torchvision import models

def build_feature_extractor():
    
    vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

    
    class FeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.features   = vgg16.features       
            self.avgpool    = vgg16.avgpool          
            self.flatten    = nn.Flatten()           
            self.fc_layers  = vgg16.classifier[:4]  

        def forward(self, x):
            x = self.features(x)    
            x = self.avgpool(x)    
            x = self.flatten(x)     
            x = self.fc_layers(x)   
            return x                

    model = FeatureExtractor()
    model.eval()  
    return model


def extract_features(tensor, model):
   
    with torch.no_grad():      
        features = model(tensor)
    return features.numpy().squeeze()  


def extract_all_features(dataset, model):
  
    all_features = {}
    for filename, tensor in dataset.items():
        feat = extract_features(tensor, model)
        all_features[filename] = feat
        print(f"  Features extracted: {filename} → vector shape {feat.shape}")
    return all_features


print("\n--- Building VGG16 feature extractor ---")
model = build_feature_extractor()
print("Model ready!")

print("\n--- Extracting deep features from dataset ---")
dataset_features = extract_all_features(dataset_images, model)

print(f"\nTotal feature vectors: {len(dataset_features)}")
print(f"Each vector has {list(dataset_features.values())[0].shape[0]} dimensions")

def load_generated_images(folder_path = "generated_images"):
    print(f"\n--- Loading generated images from '{folder_path}' ---")
    generated_images = load_dataset(folder_path)

    if len(generated_images) == 0:
        print("No generated images found!")
        print("Please add images into your generated_images folder")
    else:
        print(f"Total generated images loaded: {len(generated_images)}")

        return generated_images

def extract_generated_features(generated_images, model):
    print(f"Extracting features from generated images")
    generated_features = extract_all_features(generated_images, model)

    print(f"Total generated feature vectors: {len(generated_features)}")
    return generated_features

generated_images = load_generated_images("generated_images")
generated_features = extract_generated_features(generated_images, model)

print("\n--- All features have been extracted successfully! ---")
print(f"Dataset images : {len(dataset_features)} feature vectors")
print(f"Generated images : {len(generated_features)} feature vectors")
print(f"Each vector size : 4096 dimensions")

def euclidean_distance(vector1, vector2):
    return float((np.linalg.norm(vector1 - vector2)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def euclidean_distance(vector1, vector2):
   
    return float(np.linalg.norm(vector1 - vector2))


def distance_to_similarity(distance, scale=1000.0):
    """
    Converts a raw distance into a similarity score
    between 0.0 and 1.0.
    score = 1 / (1 + distance/scale)
    1.0 = identical, approaches 0.0 as distance grows
    """
    return 1.0 / (1.0 + distance / scale)



def compute_similarity(dataset_features, generated_features):
    
    rows = []
    for d_name, d_feat in dataset_features.items():
        for g_name, g_feat in generated_features.items():
            dist  = euclidean_distance(d_feat, g_feat)
            score = distance_to_similarity(dist)
            rows.append({
                "dataset_image"   : d_name,
                "generated_image" : g_name,
                "distance"        : round(dist,  2),
                "similarity_score": round(score, 4),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values("similarity_score", ascending=False)
    df = df.reset_index(drop=True)
    return df

def plot_heatmap(df):
    """
    Draws a colour heatmap of similarity scores.
    Green = similar, Red = different.
    """
    pivot = df.pivot(
        index="dataset_image",
        columns="generated_image",
        values="similarity_score"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Similarity Score")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_title("Perceptual Similarity — Real vs AI Generated\n(VGG16 + Euclidean Distance)")
    ax.set_xlabel("Generated Images")
    ax.set_ylabel("Dataset Images")

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.values[i,j]:.3f}",
                    ha="center", va="center", fontsize=7)
    plt.tight_layout()
    plt.savefig("similarity_heatmap.png", dpi=150)
    plt.show()
    print("Heatmap saved as similarity_heatmap.png")


print("\n--- Computing similarity scores ---")
df = compute_similarity(dataset_features, generated_features)

print("\n── Top 5 most similar pairs ──────────────────")
print(df.head(5).to_string(index=False))

print("\n── Summary statistics ────────────────────────")
print(f"Mean similarity  : {df['similarity_score'].mean():.4f}")
print(f"Highest similarity: {df['similarity_score'].max():.4f}")
print(f"Lowest similarity : {df['similarity_score'].min():.4f}")

df.to_csv("similarity_results.csv", index=False)
print("\nFull results saved to similarity_results.csv")

print("\n--- Generating heatmap ---")
plot_heatmap(df)

print("\n✅ Pipeline complete!")
