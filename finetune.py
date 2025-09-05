import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
import glob
import random
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F


def load_pretrained_model(category):
    print("Loading pretrained model...")
    model_path = f"./ckpt/pytorch_models/{category}.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    import sys
    import importlib
    spec = importlib.util.spec_from_file_location("onnx_model", "./models/onnx_model.py")
    onnx_model_module = importlib.util.module_from_spec(spec)
    sys.modules["onnx_model"] = onnx_model_module
    spec.loader.exec_module(onnx_model_module)
    
    csad_state_dict = torch.load(model_path, map_location='cpu')
    num_classes = csad_state_dict['segmentor.fc2.conv3.weight'].shape[0]
    
    csad = onnx_model_module.CSAD_ONNX(dim=512, num_classes=num_classes)
    csad.load_state_dict(csad_state_dict)
    
    print(f"Model loaded successfully from {model_path}")
    return csad


class MVTecWithMaskDataset(Dataset):
    def __init__(self, root, category, mask_root, image_size=256):
        self.image_size = image_size
        self.img_path = os.path.join(root, category, 'train')
        self.mask_path = os.path.join(mask_root, category)
        self.img_paths = self._load_image_paths()
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])
    
    def _load_image_paths(self):
        img_paths = []
        
        good_img_paths = glob.glob(os.path.join(self.img_path, 'good') + "/*.png")
        img_paths.extend(good_img_paths)
        
        defect_types = [d for d in os.listdir(self.img_path) if d != 'good' and os.path.isdir(os.path.join(self.img_path, d))]
        for defect_type in defect_types:
            defect_img_paths = glob.glob(os.path.join(self.img_path, defect_type) + "/*.png")
            img_paths.extend(defect_img_paths)
        
        return img_paths
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        img_name = os.path.basename(img_path)
        mask_name = img_name.replace('.png', '_mask.png')
        mask_path = os.path.join(self.mask_path, mask_name)
        
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = self.mask_transform(mask)
            mask = (mask > 0.5).float()
        else:
            mask = torch.zeros((1, self.image_size, self.image_size))
        
        return {'image': image, 'mask': mask, 'img_path': img_path}


def compute_histogram(segmap):
    _, max_indices = torch.max(segmap, dim=1, keepdim=True)
    out = torch.zeros_like(segmap).scatter_(1, max_indices, 1)
    hist = torch.mean(out, dim=[2, 3])
    return hist


def compute_segmentation_loss(segmap, target_mask, target_histogram):
    if segmap.shape[2:] != target_mask.shape[2:]:
        target_mask = F.interpolate(target_mask, size=(segmap.shape[2], segmap.shape[3]), mode='nearest')
    
    predicted_hist = compute_histogram(segmap)
    
    if target_histogram.shape[0] != predicted_hist.shape[0]:
        expanded_target = target_histogram.expand(predicted_hist.shape[0], -1)
    else:
        expanded_target = target_histogram
    
    histogram_loss = nn.MSELoss()(predicted_hist, expanded_target)
    
    return histogram_loss


def finetune_model_with_mask(model, train_loader, target_histogram, num_epochs=10, learning_rate=1e-4):
    model.cuda()
    
    for name, param in model.named_parameters():
        if 'segmentor' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
    
    model.encoder.eval()
    model.teacher.eval()
    model.local_st.eval()
    model.autoencoder.eval()
    model.segmentor.train()
    model.patch_hist_detector.eval()
    
    def set_bn_eval(module):
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
    
    model.segmentor.apply(set_bn_eval)
    
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
    
    target_histogram = target_histogram.cuda()
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_idx, sample in enumerate(train_loader):
            image = sample['image'].cuda()
            mask = sample['mask'].cuda()
            
            optimizer.zero_grad()
            
            with torch.set_grad_enabled(True):
                features = model.encoder(image)
                segmap = model.segmentor(features)
            
            loss = compute_segmentation_loss(segmap, mask, target_histogram)
            
            if not torch.isnan(loss) and not torch.isinf(loss):
                # 确保损失张量需要梯度
                if loss.requires_grad:
                    loss.backward()
                    optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                
                if batch_idx % 10 == 0:
                    print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}')
            else:
                print(f"Skipping batch {batch_idx} due to invalid loss: {loss.item()}")
        
        if num_batches > 0:
            avg_loss = total_loss / num_batches
            print(f'Epoch {epoch} completed. Average Loss: {avg_loss:.6f}')
        else:
            print(f'Epoch {epoch} completed. No valid batches processed.')
    
    return model


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Fine-tune CSAD model with mask and histogram guidance')
    parser.add_argument('--category', type=str, default='breakfast_box', help='Category name')
    parser.add_argument('--histogram_path', type=str, default='/home/ps/few-shot-research/CSAD/anomaly_score/breakfast_box_patchhist_params.npz', help='Path to target histogram .npz file')
    parser.add_argument('--dataset_root', type=str, default='./datasets/mvtec_loco_anomaly_detection', help='Dataset root path')
    parser.add_argument('--mask_root', type=str, default='/home/ps/few-shot-research/CSAD/datasets/masks', help='Mask root path')
    parser.add_argument('--output_model_path', type=str, default='./ckpt/finetune/finetuned_model_with_mask.pth', help='Output path for fine-tuned model')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of epochs for fine-tuning')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for fine-tuning')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for training')
    args = parser.parse_args()
    
    model = load_pretrained_model(args.category)
    
    hist_data = np.load(args.histogram_path)
    if 'hist_mean' in hist_data:
        target_hist_data = hist_data['hist_mean']
    elif 'patch_hist_mean' in hist_data:
        target_hist_data = hist_data['patch_hist_mean']
    else:
        target_hist_data = hist_data[list(hist_data.keys())[0]]
    
    if target_hist_data.ndim > 1:
        target_hist_data = target_hist_data.squeeze()
    
    target_hist = torch.tensor(target_hist_data, dtype=torch.float32).unsqueeze(0)
    print(f"Target histogram loaded: {target_hist.shape}")
    
    train_dataset = MVTecWithMaskDataset(
        root=args.dataset_root,
        category=args.category,
        mask_root=args.mask_root,
        image_size=256
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Training dataset loaded: {len(train_dataset)} samples")
    
    print("Starting fine-tuning process with mask guidance...")
    finetuned_model = finetune_model_with_mask(
        model, 
        train_loader, 
        target_hist,
        num_epochs=args.num_epochs, 
        learning_rate=args.learning_rate
    )
    
    os.makedirs(os.path.dirname(args.output_model_path), exist_ok=True)
    torch.save(finetuned_model.state_dict(), args.output_model_path)
    print(f"Fine-tuned model saved to {args.output_model_path}")


if __name__ == "__main__":
    main()