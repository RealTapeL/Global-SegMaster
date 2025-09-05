import torch
import torch.onnx
import timm
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
import os
import tqdm
import argparse
import time
from data_loader import MVTecLOCODataset

def load_torch_model(category):
    from models.onnx_model import ResNetTeacher,CSAD_ONNX,FixedPatchClassDetector
    print("Loading checkpoint...")
    lgst_ckpt = torch.load(f"./ckpt/best_{category}.pth")
    teacher = ResNetTeacher(out_dim=512,feat_size=64)
    teacher.proj.weight = lgst_ckpt['teacher'].proj.weight
    # 修改为从本地路径加载模型
    encoder = timm.create_model('wide_resnet50_2',
                                          pretrained=False,
                                          features_only=True,
                                          out_indices=[1,2,3])
    # 手动加载本地模型权重
    state_dict = torch.load('./wide_resnet50_2.tv2_in1k/pytorch_model.bin')
    encoder.load_state_dict(state_dict, strict=False)
    local_st = lgst_ckpt['student']
    autoencoder = lgst_ckpt['autoencoder']
    q_st_start = lgst_ckpt['q_st_start']
    q_st_end = lgst_ckpt['q_st_end']
    q_ae_start = lgst_ckpt['q_ae_start']
    q_ae_end = lgst_ckpt['q_ae_end']
    teacher_mean =  lgst_ckpt['teacher_mean']
    teacher_std = lgst_ckpt['teacher_std']

    # load patch hist branch
    segmentor = torch.load(f"./ckpt/segmentor_{category}_256.pth")
    patch_hist_detector = FixedPatchClassDetector(
        num_classes=segmentor.fc2.conv3.out_channels
        ,segmap_size=256,
        use_nahalanobis=True
    )
    patch_hist_params = np.load(f"./anomaly_score/{category}_patchhist_params.npz")
    detector_params = {}
    detector_params['hist_mean'] = torch.tensor(patch_hist_params['hist_mean'],dtype=torch.float32)
    detector_params['hist_invcov'] = torch.tensor(patch_hist_params['hist_invcov'],dtype=torch.float32)
    detector_params['patch_hist_mean'] = torch.tensor(patch_hist_params['patch_hist_mean'],dtype=torch.float32)
    detector_params['patch_hist_invcov'] = torch.tensor(patch_hist_params['patch_hist_invcov'],dtype=torch.float32)
    hist_val_score = patch_hist_params['hist_val_score']
    q = np.quantile(hist_val_score,0.2)
    p = np.quantile(hist_val_score,0.8)
    hist_val_score = hist_val_score[(hist_val_score>q) & (hist_val_score<p)]
    detector_params['hist_val_mean'] = torch.tensor(np.mean(hist_val_score),dtype=torch.float32)
    hist_val_std = np.std(hist_val_score) if np.std(hist_val_score) > 1e-3 else 1
    detector_params['hist_val_std'] = torch.tensor(hist_val_std,dtype=torch.float32)
    
    patch_hist_val_score = patch_hist_params['patch_hist_val_score']
    q = np.quantile(patch_hist_val_score,0.2)
    p = np.quantile(patch_hist_val_score,0.8)
    patch_hist_val_score = patch_hist_val_score[(patch_hist_val_score>q) & (patch_hist_val_score<p)]
    detector_params['patch_hist_val_mean'] = torch.tensor(np.mean(patch_hist_val_score),dtype=torch.float32)
    patch_hist_val_std = np.std(patch_hist_val_score) if np.std(patch_hist_val_score) > 1e-3 else 1
    detector_params['patch_hist_val_std'] = torch.tensor(patch_hist_val_std,dtype=torch.float32)
    
    patch_hist_detector.set_params(detector_params)



    lgst_val = np.load(f"./anomaly_score/{category}_LGST_val_score.npy")
    q = np.quantile(lgst_val,0.2)
    p = np.quantile(lgst_val,0.8)
    lgst_val = lgst_val[(lgst_val>q) & (lgst_val<p)]
    lgst_mean = np.mean(lgst_val)
    lgst_std = np.std(lgst_val) if np.std(lgst_val) > 1e-3 else 1

    patch_hist_val = np.load(f"./anomaly_score/{category}_patchhist_val_score.npy")
    q = np.quantile(patch_hist_val,0.2)
    p = np.quantile(patch_hist_val,0.8)
    patch_hist_val = patch_hist_val[(patch_hist_val>q) & (patch_hist_val<p)]
    patch_hist_mean = np.mean(patch_hist_val)
    patch_hist_std = np.std(patch_hist_val) if np.std(patch_hist_val) > 1e-3 else 1

    params = {
        'teacher_mean':teacher_mean,
        'teacher_std':teacher_std,
        'q_st_start':q_st_start,
        'q_st_end':q_st_end,
        'q_ae_start':q_ae_start,
        'q_ae_end':q_ae_end,
        'lgst_mean':torch.tensor(lgst_mean,dtype=torch.float32),
        'lgst_std':torch.tensor(lgst_std,dtype=torch.float32),
        'patchhist_mean':torch.tensor(patch_hist_mean,dtype=torch.float32),
        'patchhist_std':torch.tensor(patch_hist_std,dtype=torch.float32)
    }

    models = {
        'encoder':encoder.eval(),
        'teacher':teacher.eval(),
        'local_st':local_st.eval(),
        'autoencoder':autoencoder.eval(),
        'segmentor':segmentor.eval(),
        'patch_hist_detector':patch_hist_detector.eval(),
        'params':params
    }

    csad = CSAD_ONNX.from_pretrained(models,params)
    return csad