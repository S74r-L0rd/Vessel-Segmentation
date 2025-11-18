import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

def check_dir_exist(dir):
    """create directories"""
    if os.path.exists(dir):
        return
    else:
        names = os.path.split(dir)
        dir = ''
        for name in names:
            dir = os.path.join(dir, name)
            if not os.path.exists(dir):
                try:
                    os.mkdir(dir)
                except:
                    pass
        print('dir', '\'' + dir + '\'', 'is created.')

def cal_miou(pred, target, num_classes=2):
    """
    Calculate mean Intersection over Union (mIoU) for binary segmentation.
    pred and target should be [B, H, W] with class indices (0 or 1).
    
    Args:
        pred: Tensor or NumPy array of shape [B, H, W] with predicted class indices.
        target: Tensor or NumPy array of shape [B, H, W] with ground truth class indices.
        num_classes: Number of classes (default=2 for binary segmentation).
    
    Returns:
        Mean IoU across all samples and classes.
    """
    # Convert to NumPy if inputs are tensors
    if torch.is_tensor(pred):
        pred = pred.cpu().numpy()
    if torch.is_tensor(target):
        target = target.cpu().numpy()

    batch_size = pred.shape[0]
    ious = []

    # Process each sample in the batch
    for b in range(batch_size):
        sample_ious = []
        for cls in range(num_classes):
            pred_c = (pred[b] == cls)  # Binary mask for class cls in prediction
            true_c = (target[b] == cls)  # Binary mask for class cls in ground truth
            intersection = np.logical_and(pred_c, true_c).sum()
            union = np.logical_or(pred_c, true_c).sum()
            
            # If no pixels of this class in both pred and target, skip this class for the sample
            if union == 0:
                continue  # Skip to avoid inflating IoU
            else:
                sample_ious.append(intersection / (union + 1e-10))  # Small epsilon for numerical stability
        
        # If no valid classes for this sample (e.g., all unions are zero), skip the sample
        if len(sample_ious) == 0:
            continue
        ious.append(np.mean(sample_ious))
    
    # Return mean IoU across all samples; if no valid samples, return 0
    return np.mean(ious) if ious else 0.0

class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth=1, p=2, reduction='mean'):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction

    def forward(self, predict, target):
        assert predict.shape[0] == target.shape[0], "predict & target batch size don't match"
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)
        num = torch.sum(torch.mul(predict, target), dim=1) + self.smooth
        den = torch.sum(predict.pow(self.p) + target.pow(self.p), dim=1) + self.smooth
        loss = 1 - num / den
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise Exception('Unexpected reduction {}'.format(self.reduction))
        
def dice_score(pred, target, num_classes=None, ignore_index=None, eps=1e-7):
    """
    Compute Dice score.

    If num_classes is None or <= 2, treat pred and target as binary masks {0,1}.
    Otherwise compute macro Dice over all classes, optionally ignoring one class
    (for example background).

    pred, target: tensors of shape [N,H,W], [N,1,H,W] or [H,W]
    """
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    # ----- binary Dice (default path, compatible with your earlier usage) -----
    if num_classes is None or num_classes <= 2:
        pred_f = pred.float()
        target_f = target.float()
        intersection = (pred_f * target_f).sum(dim=(1, 2))
        union = pred_f.sum(dim=(1, 2)) + target_f.sum(dim=(1, 2))
        dice = (2.0 * intersection + eps) / (union + eps)
        return dice.mean().item()

    # ----- multi-class Dice -----
    n, h, w = pred.shape
    pred_mc = pred.clone()
    target_mc = target.clone()

    if ignore_index is not None:
        valid_mask = target_mc != ignore_index
        pred_mc = torch.where(valid_mask, pred_mc, torch.zeros_like(pred_mc))
        target_mc = torch.where(valid_mask, target_mc, torch.zeros_like(target_mc))

    pred_onehot = F.one_hot(pred_mc, num_classes=num_classes)  # [N,H,W,C]
    target_onehot = F.one_hot(target_mc, num_classes=num_classes)
    pred_onehot = pred_onehot.permute(0, 3, 1, 2).float()     # [N,C,H,W]
    target_onehot = target_onehot.permute(0, 3, 1, 2).float()

    dims = (0, 2, 3)
    intersection = (pred_onehot * target_onehot).sum(dim=dims)
    cardinality = pred_onehot.sum(dim=dims) + target_onehot.sum(dim=dims)
    dice_per_class = (2.0 * intersection + eps) / (cardinality + eps)

    if ignore_index is not None and 0 <= ignore_index < num_classes:
        mask = torch.ones_like(dice_per_class, dtype=torch.bool)
        mask[ignore_index] = False
        dice_per_class = dice_per_class[mask]

    return dice_per_class.mean().item()

def auc_score(probs, target):
    """
    Compute ROC AUC for binary segmentation.

    probs: tensor with values in [0,1], shape [N,H,W] or [N,1,H,W]
    target: tensor with values in {0,1}, same spatial shape as probs
    Returns a single float or None if AUC is undefined.
    """
    if probs.dim() == 4:
        probs = probs.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)

    probs_np = probs.detach().cpu().numpy().ravel()
    target_np = target.detach().cpu().numpy().ravel()

    # If there is only one class present, AUC is undefined
    if len(np.unique(target_np)) < 2:
        return None

    return roc_auc_score(target_np, probs_np)

def precision_recall_f1(pred, target, num_classes, average="macro"):
    """
    Compute pixel-wise precision, recall and F1-score for segmentation.

    pred, target: integer class maps of shape [N,H,W] or [N,1,H,W] or [H,W]
    num_classes: total number of classes (including background)
    average: "macro" or "micro"
    """
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)
    if pred.dim() == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    y_true = target.view(-1).cpu().numpy()
    y_pred = pred.view(-1).cpu().numpy()
    labels = np.arange(num_classes)

    precision = precision_score(
        y_true, y_pred,
        labels=labels,
        average=average,
        zero_division=0,
    )
    recall = recall_score(
        y_true, y_pred,
        labels=labels,
        average=average,
        zero_division=0,
    )
    f1 = f1_score(
        y_true, y_pred,
        labels=labels,
        average=average,
        zero_division=0,
    )
    return precision, recall, f1