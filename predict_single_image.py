import torch
import torch.nn.functional as F
import numpy as np
import os
import argparse
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from models.onnx_model import CSAD_ONNX


def load_model(category):
    print("Loading checkpoint...")
    # model_path = f"./ckpt/pytorch_models/{category}.pth"
    model_path="/home/ps/few-shot-research/CSAD/ckpt/finetune/finetuned_model_with_mask.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    csad_state_dict = torch.load(model_path, map_location='cpu')
    num_classes = csad_state_dict['segmentor.fc2.conv3.weight'].shape[0]
    
    csad = CSAD_ONNX(dim=512, num_classes=num_classes)
    csad.load_state_dict(csad_state_dict)
    csad.eval()
    
    print(f"Model loaded successfully from {model_path}")
    return csad


def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (256, 256))
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0)
    
    return image_tensor, image


def predict_single_image(model, image_tensor, original_image, output_dir, category):
    # Define colors for classes
    colors = [
        [0, 0, 0],       # Background - black
        [255, 0, 0],     # Class 1 - red
        [0, 255, 0],     # Class 2 - green
        [0, 0, 255],     # Class 3 - blue
        [255, 255, 0],   # Class 4 - cyan
        [255, 0, 255],   # Class 5 - magenta
    ]
    
    # Convert colors for matplotlib (RGB 0-1 range)
    colors_for_plot = [(r/255, g/255, b/255) for r, g, b in colors]
    
    with torch.no_grad():
        feat = model.encoder(image_tensor.cuda())
        segmap = model.segmentor(feat)
        
        _, max_indices = torch.max(segmap, dim=1)
        out = torch.zeros_like(segmap)
        out.scatter_(1, max_indices.unsqueeze(1), 1)
        hist = torch.mean(out, dim=[2, 3])
        
        hist_data = hist.cpu().numpy().flatten()
        class_names = [f"Class_{i}" for i in range(len(hist_data))]
        
        # Save histogram data to text file
        os.makedirs(os.path.join(output_dir, "info"), exist_ok=True)
        hist_path = os.path.join(output_dir, "info", "histogram.txt")
        with open(hist_path, "w") as f:
            for i, value in enumerate(hist_data):
                f.write(f"{class_names[i]}: {value}\n")
        
        # Generate histogram visualization (excluding background class)
        non_background_hist_data = hist_data[1:]
        non_background_colors = colors_for_plot[1:]
        non_background_class_names = [f"Class_{i}" for i in range(1, len(hist_data))]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(range(len(non_background_hist_data)), non_background_hist_data, 
                      color=non_background_colors)
        
        plt.xlabel('Class')
        plt.ylabel('Probability')
        plt.title('Class Histogram')
        plt.xticks(range(len(non_background_hist_data)), non_background_class_names)
        
        # Add value labels
        for i, (bar, value) in enumerate(zip(bars, non_background_hist_data)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                     f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        # Save histogram image
        hist_image_path = os.path.join(output_dir, "info", "mean_hist_0.png")
        plt.savefig(hist_image_path)
        plt.close()
        
        segmap_cpu = segmap.cpu()
        segmap_argmax = torch.argmax(segmap_cpu, dim=1).squeeze(0)
        
        segmap_np = segmap_argmax.numpy()
        colored_segmap = np.zeros((segmap_np.shape[0], segmap_np.shape[1], 3), dtype=np.uint8)
        
        # Generate segmentation image with consistent colors
        for i in range(min(len(colors), segmap_np.max() + 1)):
            colored_segmap[segmap_np == i] = colors[i]
        
        os.makedirs(os.path.join(output_dir, "test_seg_output"), exist_ok=True)
        seg_output_path = os.path.join(output_dir, "test_seg_output", "segmentation.png")
        cv2.imwrite(seg_output_path, cv2.cvtColor(colored_segmap, cv2.COLOR_RGB2BGR))
        
        original_path = os.path.join(output_dir, "test_seg_output", "original.png")
        cv2.imwrite(original_path, cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR))
        
        overlay = cv2.addWeighted(original_image, 0.7, colored_segmap, 0.3, 0)
        overlay_path = os.path.join(output_dir, "test_seg_output", "overlay.png")
        cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        print(f"Histogram data saved to: {hist_path}")
        print(f"Histogram image saved to: {hist_image_path}")
        print(f"Segmentation map saved to: {seg_output_path}")
        print(f"Original image saved to: {original_path}")
        print(f"Overlay image saved to: {overlay_path}")
        
        patch_hist_score = model.patch_hist_detector(segmap)
        teacher_feat = model.teacher(feat)
        teacher_feat = (teacher_feat - model.teacher_mean) / model.teacher_std
        local_feat, global_feat = model.local_st(image_tensor.cuda())
        ae_global_feat = model.autoencoder(image_tensor.cuda())
        
        diff_local = torch.pow(teacher_feat - local_feat, 2).mean(1)
        diff_global = torch.pow(global_feat - ae_global_feat, 2).mean(1)
        
        diff_local = 0.1 * (diff_local - model.q_st_start) / (model.q_st_end - model.q_st_start)
        diff_global = 0.1 * (diff_global - model.q_ae_start) / (model.q_ae_end - model.q_ae_start)
        
        LGST_score = torch.amax(diff_local + diff_global, dim=(1, 2))
        
        LGST_score = (LGST_score - model.lgst_mean) / model.lgst_std
        patch_hist_score = (patch_hist_score - model.patch_hist_mean) / model.patch_hist_std
        
        final_score = (LGST_score + patch_hist_score).item()
        
        print(f"Anomaly score: {final_score}")
        
        return hist_data, final_score


def main():
    parser = argparse.ArgumentParser(description='Predict anomaly for a single image')
    parser.add_argument('--image_path', type=str, default='/home/ps/few-shot-research/CSAD/datasets/mvtec_loco_anomaly_detection/breakfast_box/test/logical_anomalies/000.png', help='Path to the input image')
    parser.add_argument('--category', type=str, default='breakfast_box', help='Category name')
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = load_model(args.category)
    model.to(device)
    
    image_tensor, original_image = preprocess_image(args.image_path)
    image_tensor = image_tensor.to(device)
    
    output_dir = os.path.join(args.output_dir, args.category)
    hist_data, anomaly_score = predict_single_image(
        model, image_tensor, original_image, output_dir, args.category
    )
    
    print("Prediction completed successfully!")
    print(f"Anomaly score: {anomaly_score}")


if __name__ == "__main__":
    main()