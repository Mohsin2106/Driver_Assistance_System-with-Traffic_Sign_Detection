"""
Dataset Utilities for Traffic Sign Detection
Includes dataset download, preparation, and visualization tools
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import pandas as pd
from tqdm import tqdm


class DatasetUtils:
    def __init__(self, data_dir='data/GTSRB'):
        """Initialize dataset utilities"""
        self.data_dir = data_dir
        self.num_classes = 43
        
        # Traffic sign class names
        self.class_names = {
            0: 'Speed limit (20km/h)', 1: 'Speed limit (30km/h)', 2: 'Speed limit (50km/h)',
            3: 'Speed limit (60km/h)', 4: 'Speed limit (70km/h)', 5: 'Speed limit (80km/h)',
            6: 'End of speed limit (80km/h)', 7: 'Speed limit (100km/h)', 8: 'Speed limit (120km/h)',
            9: 'No passing', 10: 'No passing for vehicles over 3.5 metric tons',
            11: 'Right-of-way at the next intersection', 12: 'Priority road',
            13: 'Yield', 14: 'Stop', 15: 'No vehicles',
            16: 'Vehicles over 3.5 metric tons prohibited', 17: 'No entry',
            18: 'General caution', 19: 'Dangerous curve to the left',
            20: 'Dangerous curve to the right', 21: 'Double curve',
            22: 'Bumpy road', 23: 'Slippery road', 24: 'Road narrows on the right',
            25: 'Road work', 26: 'Traffic signals', 27: 'Pedestrians',
            28: 'Children crossing', 29: 'Bicycles crossing', 30: 'Beware of ice/snow',
            31: 'Wild animals crossing', 32: 'End of all speed and passing limits',
            33: 'Turn right ahead', 34: 'Turn left ahead', 35: 'Ahead only',
            36: 'Go straight or right', 37: 'Go straight or left', 38: 'Keep right',
            39: 'Keep left', 40: 'Roundabout mandatory', 41: 'End of no passing',
            42: 'End of no passing by vehicles over 3.5 metric tons'
        }
    
    def download_instructions(self):
        """Print instructions for downloading the dataset"""
        print("\n" + "="*60)
        print("📥 DATASET DOWNLOAD INSTRUCTIONS")
        print("="*60)
        print("\nGerman Traffic Sign Recognition Benchmark (GTSRB)")
        print("\nOption 1: Kaggle (Recommended)")
        print("  1. Visit: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign")
        print("  2. Click 'Download' button")
        print("  3. Extract the zip file to 'data/GTSRB' directory")
        print("\nOption 2: Official Dataset")
        print("  1. Visit: https://benchmark.ini.rub.de/gtsrb_dataset.html")
        print("  2. Download the training and test sets")
        print("  3. Extract to 'data/GTSRB' directory")
        print("\nExpected directory structure:")
        print("  data/GTSRB/")
        print("  ├── Train/")
        print("  │   ├── 0/")
        print("  │   ├── 1/")
        print("  │   ├── ...")
        print("  │   └── 42/")
        print("  └── Test/ (optional)")
        print("\n" + "="*60)
    
    def verify_dataset(self):
        """Verify dataset structure and count samples"""
        print("\n🔍 Verifying Dataset...")
        
        if not os.path.exists(self.data_dir):
            print(f"❌ Dataset directory not found: {self.data_dir}")
            self.download_instructions()
            return False
        
        train_dir = os.path.join(self.data_dir, 'Train')
        if not os.path.exists(train_dir):
            print(f"❌ Training directory not found: {train_dir}")
            return False
        
        class_counts = {}
        total_images = 0
        
        print("\n📊 Counting images per class...")
        for class_id in tqdm(range(self.num_classes)):
            class_folder = os.path.join(train_dir, str(class_id))
            
            if os.path.exists(class_folder):
                count = len([f for f in os.listdir(class_folder) 
                           if f.endswith(('.png', '.jpg', '.ppm'))])
                class_counts[class_id] = count
                total_images += count
            else:
                class_counts[class_id] = 0
        
        print(f"\n✓ Dataset verified!")
        print(f"  Total classes: {self.num_classes}")
        print(f"  Total images: {total_images}")
        print(f"  Images per class (avg): {total_images / self.num_classes:.0f}")
        print(f"  Min images in a class: {min(class_counts.values())}")
        print(f"  Max images in a class: {max(class_counts.values())}")
        
        return True, class_counts
    
    def visualize_dataset(self, num_samples=5, save_path='data/dataset_visualization.png'):
        """Visualize sample images from each class"""
        print("\n🎨 Creating dataset visualization...")
        
        train_dir = os.path.join(self.data_dir, 'Train')
        
        # Select classes to display (evenly distributed)
        classes_to_show = list(range(0, self.num_classes, max(1, self.num_classes // 9)))[:9]
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        axes = axes.ravel()
        
        for idx, class_id in enumerate(classes_to_show):
            class_folder = os.path.join(train_dir, str(class_id))
            
            if os.path.exists(class_folder):
                images = [f for f in os.listdir(class_folder) 
                         if f.endswith(('.png', '.jpg', '.ppm'))]
                
                if images:
                    # Load random image
                    img_path = os.path.join(class_folder, np.random.choice(images))
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    axes[idx].imshow(img)
                    axes[idx].set_title(f"Class {class_id}: {self.class_names[class_id]}", 
                                       fontsize=10)
                    axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualization saved to {save_path}")
        plt.close()
    
    def plot_class_distribution(self, class_counts, save_path='data/class_distribution.png'):
        """Plot class distribution bar chart"""
        print("\n📊 Creating class distribution plot...")
        
        classes = list(class_counts.keys())
        counts = list(class_counts.values())
        
        plt.figure(figsize=(20, 6))
        bars = plt.bar(classes, counts, color='steelblue', alpha=0.8)
        
        # Color bars with very low counts
        min_count = min(counts)
        for i, bar in enumerate(bars):
            if counts[i] < min_count * 1.5:
                bar.set_color('coral')
        
        plt.xlabel('Class ID', fontsize=12)
        plt.ylabel('Number of Images', fontsize=12)
        plt.title('Traffic Sign Dataset - Class Distribution', fontsize=14, fontweight='bold')
        plt.xticks(classes, fontsize=8)
        plt.grid(axis='y', alpha=0.3)
        
        # Add average line
        avg_count = np.mean(counts)
        plt.axhline(y=avg_count, color='red', linestyle='--', 
                   label=f'Average: {avg_count:.0f}', linewidth=2)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Distribution plot saved to {save_path}")
        plt.close()
    
    def create_class_reference(self, save_path='data/class_reference.png'):
        """Create a reference sheet with all traffic sign classes"""
        print("\n📋 Creating class reference sheet...")
        
        train_dir = os.path.join(self.data_dir, 'Train')
        
        # Create grid: 7 rows x 7 columns = 49 slots (for 43 classes)
        rows, cols = 7, 7
        fig, axes = plt.subplots(rows, cols, figsize=(20, 20))
        axes = axes.ravel()
        
        for class_id in range(self.num_classes):
            class_folder = os.path.join(train_dir, str(class_id))
            
            if os.path.exists(class_folder):
                images = [f for f in os.listdir(class_folder) 
                         if f.endswith(('.png', '.jpg', '.ppm'))]
                
                if images:
                    # Load first image
                    img_path = os.path.join(class_folder, images[0])
                    img = cv2.imread(img_path)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (64, 64))
                    
                    axes[class_id].imshow(img)
                    axes[class_id].set_title(f"{class_id}: {self.class_names[class_id]}", 
                                           fontsize=7, wrap=True)
                    axes[class_id].axis('off')
        
        # Hide unused subplots
        for i in range(self.num_classes, rows * cols):
            axes[i].axis('off')
        
        plt.suptitle('Traffic Sign Classes Reference', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Class reference saved to {save_path}")
        plt.close()
    
    def analyze_image_properties(self):
        """Analyze image properties (size, aspect ratio, etc.)"""
        print("\n🔬 Analyzing image properties...")
        
        train_dir = os.path.join(self.data_dir, 'Train')
        
        widths = []
        heights = []
        aspect_ratios = []
        
        # Sample 1000 random images
        sample_count = 0
        max_samples = 1000
        
        for class_id in range(self.num_classes):
            if sample_count >= max_samples:
                break
                
            class_folder = os.path.join(train_dir, str(class_id))
            
            if os.path.exists(class_folder):
                images = [f for f in os.listdir(class_folder) 
                         if f.endswith(('.png', '.jpg', '.ppm'))]
                
                for img_name in images[:10]:  # Sample 10 from each class
                    if sample_count >= max_samples:
                        break
                    
                    img_path = os.path.join(class_folder, img_name)
                    img = cv2.imread(img_path)
                    
                    if img is not None:
                        h, w = img.shape[:2]
                        widths.append(w)
                        heights.append(h)
                        aspect_ratios.append(w / h)
                        sample_count += 1
        
        print(f"\n📊 Image Properties Analysis (from {sample_count} samples):")
        print(f"  Width  - Min: {min(widths)}, Max: {max(widths)}, Avg: {np.mean(widths):.1f}")
        print(f"  Height - Min: {min(heights)}, Max: {max(heights)}, Avg: {np.mean(heights):.1f}")
        print(f"  Aspect Ratio - Min: {min(aspect_ratios):.2f}, Max: {max(aspect_ratios):.2f}, Avg: {np.mean(aspect_ratios):.2f}")


def main():
    """Main utility script"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Dataset Utilities')
    parser.add_argument('--data_dir', type=str, default='data/GTSRB',
                       help='Path to GTSRB dataset')
    parser.add_argument('--action', type=str, default='all',
                       choices=['verify', 'visualize', 'analyze', 'all'],
                       help='Action to perform')
    
    args = parser.parse_args()
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    utils = DatasetUtils(data_dir=args.data_dir)
    
    if args.action in ['verify', 'all']:
        result = utils.verify_dataset()
        if isinstance(result, tuple):
            verified, class_counts = result
            if verified and args.action == 'all':
                utils.plot_class_distribution(class_counts)
        elif not result:
            return
    
    if args.action in ['visualize', 'all']:
        utils.visualize_dataset()
        utils.create_class_reference()
    
    if args.action in ['analyze', 'all']:
        utils.analyze_image_properties()
    
    print("\n✓ Dataset utilities completed!")


if __name__ == "__main__":
    main()
