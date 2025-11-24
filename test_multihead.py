import os
import sys
import logging
from typing import List, Optional

import cv2
import natsort
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from models.multihead_unetpp import MultiHeadUNetPP
from options.multihead_options import MultiHeadOptions
import utils


class MultiHeadCubeDataset(Dataset):
    """
    Dataset for multi-head testing.

    It expects the same file names to exist in each input modality folder
    and in each label modality folder (if ground truth is available).
    """
    def __init__(
        self,
        data_dir: str,
        data_id: List[int],
        data_size: List[int],
        input_modalities: List[str],
        headA_modalities: List[str],
        headB_modalities: List[str],
        headC_modalities: Optional[List[str]] = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.start_id = data_id[0]
        self.end_id = data_id[1]
        self.data_size = tuple(data_size)
        self.input_modalities = input_modalities
        self.headA_modalities = headA_modalities or []
        self.headB_modalities = headB_modalities or []
        self.headC_modalities = headC_modalities or []

        if self.end_id <= self.start_id:
            raise ValueError(f"Invalid data_id range: {data_id}")

        first_modal = self.input_modalities[0]
        first_dir = os.path.join(self.data_dir, first_modal)
        if not os.path.isdir(first_dir):
            raise FileNotFoundError(f"Input modality folder not found: {first_dir}")

        imglist = [f for f in os.listdir(first_dir)
                   if f.lower().endswith(('.tif', '.png', '.bmp', '.jpg'))]
        imglist = natsort.natsorted(imglist)
        self.sample_names = imglist[self.start_id:self.end_id]
        if not self.sample_names:
            raise ValueError(f"No images found in range {data_id} for modality {first_modal}")

        logging.info(f"MultiHead test dataset using {len(self.sample_names)} samples from {first_modal}")

    def __len__(self) -> int:
        return len(self.sample_names)

    def _load_image(self, modal: str, name: str) -> np.ndarray:
        path = os.path.join(self.data_dir, modal, name)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to load image: {path}")
        if img.shape[:2] != self.data_size:
            img = cv2.resize(img, self.data_size, interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        return img

    def _build_multiclass_label(self, modalities: List[str], name: str) -> Optional[np.ndarray]:
        if not modalities:
            return None
        h, w = self.data_size
        label = np.zeros((h, w), dtype=np.int64)  # 0 = background
        for class_idx, modal in enumerate(modalities, start=1):
            modal_path = os.path.join(self.data_dir, modal, name)
            if not os.path.exists(modal_path):
                logging.warning(f"Label file missing for modality {modal}: {modal_path}")
                continue
            img = cv2.imread(modal_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                logging.warning(f"Failed to load label image: {modal_path}")
                continue
            if img.shape[:2] != self.data_size:
                img = cv2.resize(img, self.data_size, interpolation=cv2.INTER_NEAREST)
            mask = img > 128
            label[mask] = class_idx
        return label

    def __getitem__(self, index: int):
        name = self.sample_names[index]
        num_channels = len(self.input_modalities)
        h, w = self.data_size
        data = np.zeros((num_channels, h, w), dtype=np.float32)
        for i, modal in enumerate(self.input_modalities):
            data[i] = self._load_image(modal, name)

        label_a = self._build_multiclass_label(self.headA_modalities, name)
        label_b = self._build_multiclass_label(self.headB_modalities, name)
        label_c = self._build_multiclass_label(self.headC_modalities, name)

        data_tensor = torch.from_numpy(data.copy())
        
        # Head A: real label if available
        if label_a is not None:
            label_a_tensor = torch.from_numpy(label_a.copy())
        else:
            # empty tensor when no modalities (just in case)
            label_a_tensor = torch.empty(0, dtype=torch.long)

        # Head B: empty tensor if unused
        if label_b is not None:
            label_b_tensor = torch.from_numpy(label_b.copy())
        else:
            label_b_tensor = torch.empty(0, dtype=torch.long)

        # Head C: empty tensor because headC_modalities is [] in your config
        if label_c is not None:
            label_c_tensor = torch.from_numpy(label_c.copy())
        else:
            label_c_tensor = torch.empty(0, dtype=torch.long)

        return data_tensor, label_a_tensor, label_b_tensor, label_c_tensor, name


def get_best_model_path(models_dir: str):
    best_miou = -1.0
    best_folder = None
    if not os.path.isdir(models_dir):
        raise FileNotFoundError(f"Model directory not found: {models_dir}")
    for folder in os.listdir(models_dir):
        try:
            miou = float(folder)
            if miou > best_miou:
                best_miou = miou
                best_folder = folder
        except ValueError:
            continue
    if best_folder is None:
        raise FileNotFoundError(f"No valid model folders found in {models_dir}")
    model_folder = os.path.join(models_dir, best_folder)
    pth_files = [f for f in os.listdir(model_folder) if f.endswith('.pth')]
    if not pth_files:
        raise FileNotFoundError(f"No .pth files found in {model_folder}")
    pth_files_sorted = sorted(pth_files, key=lambda x: int(x.split('.')[0]), reverse=True)
    best_model_path = os.path.join(model_folder, pth_files_sorted[0])
    return best_model_path, best_miou


def visualize_and_save(mask: np.ndarray, save_path: str, class_names: List[str]):
    """
    Save a coloured segmentation mask with a legend.
    """
    num_classes = len(class_names)
    rng = np.random.default_rng(0)
    colors = rng.integers(low=0, high=255, size=(num_classes, 3), dtype=np.uint8)
    colors[0] = np.array([0, 0, 0], dtype=np.uint8)  # background black

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(num_classes):
        color_mask[mask == c] = colors[c]

    plt.figure(figsize=(6, 6))
    plt.imshow(color_mask)
    handles = [
        Line2D([0], [0], marker='s', color='w', label=class_names[c],
               markerfacecolor=colors[c] / 255.0, markeredgecolor='black',
               markersize=10, linewidth=0)
        for c in range(num_classes)
    ]
    plt.legend(handles=handles, bbox_to_anchor=(1.05, 1),
               loc='upper left', borderaxespad=1)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def make_class_names_from_modalities(modalities, background_name="background"):
    """
    Build human-readable class names from GT modality folder names.
    """
    names = [background_name]
    for m in modalities:
        base = m
        if base.startswith("GT_"):
            base = base[3:]
        base = base.replace("(", "").replace(")", "")
        base = base.replace("_", " ")
        base = base.strip().lower()
        names.append(base)
    return names

def test_net(net, device, opt):
    test_dataset = MultiHeadCubeDataset(
        data_dir=opt.dataroot,
        data_id=opt.test_ids,
        data_size=opt.data_size,
        input_modalities=opt.input_modalities,
        headA_modalities=opt.headA_modalities,
        headB_modalities=opt.headB_modalities,
        headC_modalities=opt.headC_modalities if opt.use_headC else [],
    )
    test_loader = DataLoader(test_dataset, batch_size=1,
                             shuffle=False, num_workers=2, pin_memory=True)

    save_root = os.path.join(opt.saveroot, 'test_multihead')
    os.makedirs(save_root, exist_ok=True)

    # accumulators for metrics per head
    metrics_a = {'miou': 0.0, 'dice': 0.0, 'prec': 0.0, 'rec': 0.0,
                 'f1': 0.0, 'auc': 0.0, 'count': 0, 'count_auc': 0}
    metrics_b = {'miou': 0.0, 'dice': 0.0, 'prec': 0.0, 'rec': 0.0,
                 'f1': 0.0, 'auc': 0.0, 'count': 0, 'count_auc': 0}
    metrics_c = {'miou': 0.0, 'dice': 0.0, 'prec': 0.0, 'rec': 0.0,
                 'f1': 0.0, 'auc': 0.0, 'count': 0, 'count_auc': 0}

    net.eval()
    with torch.no_grad():
        for images, label_a, label_b, label_c, name in test_loader:
            images = images.to(device=device, dtype=torch.float32)
            out_a, out_b, out_c = net(images)

            # ----- HEAD A -----
            if out_a is not None:
                num_classes_a = out_a.shape[1]
                pred_a = out_a.argmax(dim=1)  # [1,H,W]
                mask_a = pred_a[0].cpu().numpy()
                np.save(os.path.join(save_root, f'{name[0]}_headA.npy'), mask_a)
                class_names_a = make_class_names_from_modalities(opt.headA_modalities, background_name="background")
                visualize_and_save(
                    mask_a,
                    os.path.join(save_root, f'{name[0]}_headA.png'),
                    class_names = class_names_a
                )
                if label_a is not None:
                    gt_a = label_a.to(device=device, dtype=torch.long)
                    miou_a = utils.cal_miou(pred_a.cpu(), gt_a.cpu(), num_classes=num_classes_a)
                    dice_a = utils.dice_score(pred_a.cpu(), gt_a.cpu(),
                                              num_classes=num_classes_a, ignore_index=None)
                    prec_a, rec_a, f1_a = utils.precision_recall_f1(
                        pred_a.cpu(), gt_a.cpu(), num_classes=num_classes_a
                    )

                    metrics_a['miou'] += miou_a
                    metrics_a['dice'] += dice_a
                    metrics_a['prec'] += prec_a
                    metrics_a['rec'] += rec_a
                    metrics_a['f1'] += f1_a
                    metrics_a['count'] += 1

                    # AUC only meaningful for binary head
                    if num_classes_a == 2:
                        probs_a = torch.softmax(out_a, dim=1)[:, 1]  # foreground prob
                        auc_a = utils.auc_score(probs_a.cpu(), (gt_a == 1).long().cpu())
                        if auc_a is not None:
                            metrics_a['auc'] += auc_a
                            metrics_a['count_auc'] += 1

            # ----- HEAD B -----
            if out_b is not None:
                num_classes_b = out_b.shape[1]
                pred_b = out_b.argmax(dim=1)
                mask_b = pred_b[0].cpu().numpy()
                np.save(os.path.join(save_root, f'{name[0]}_headB.npy'), mask_b)
                class_names_b = make_class_names_from_modalities(opt.headB_modalities, background_name="background")
                visualize_and_save(
                    mask_b,
                    os.path.join(save_root, f'{name[0]}_headB.png'),
                    class_names = class_names_b
                )
                if label_b is not None:
                    gt_b = label_b.to(device=device, dtype=torch.long)
                    miou_b = utils.cal_miou(pred_b.cpu(), gt_b.cpu(), num_classes=num_classes_b)
                    dice_b = utils.dice_score(pred_b.cpu(), gt_b.cpu(),
                                              num_classes=num_classes_b, ignore_index=None)
                    prec_b, rec_b, f1_b = utils.precision_recall_f1(
                        pred_b.cpu(), gt_b.cpu(), num_classes=num_classes_b
                    )

                    metrics_b['miou'] += miou_b
                    metrics_b['dice'] += dice_b
                    metrics_b['prec'] += prec_b
                    metrics_b['rec'] += rec_b
                    metrics_b['f1'] += f1_b
                    metrics_b['count'] += 1

                    if num_classes_b == 2:
                        probs_b = torch.softmax(out_b, dim=1)[:, 1]
                        auc_b = utils.auc_score(probs_b.cpu(), (gt_b == 1).long().cpu())
                        if auc_b is not None:
                            metrics_b['auc'] += auc_b
                            metrics_b['count_auc'] += 1

            # ----- HEAD C -----
            if out_c is not None:
                num_classes_c = out_c.shape[1]
                pred_c = out_c.argmax(dim=1)
                mask_c = pred_c[0].cpu().numpy()
                np.save(os.path.join(save_root, f'{name[0]}_headC.npy'), mask_c)
                class_names_c = make_class_names_from_modalities(opt.headC_modalities, background_name="background")
                visualize_and_save(
                    mask_c,
                    os.path.join(save_root, f'{name[0]}_headC.png'),
                    class_names = class_names_c
                )
                if label_c is not None:
                    gt_c = label_c.to(device=device, dtype=torch.long)
                    miou_c = utils.cal_miou(pred_c.cpu(), gt_c.cpu(), num_classes=num_classes_c)
                    dice_c = utils.dice_score(pred_c.cpu(), gt_c.cpu(),
                                              num_classes=num_classes_c, ignore_index=None)
                    prec_c, rec_c, f1_c = utils.precision_recall_f1(
                        pred_c.cpu(), gt_c.cpu(), num_classes=num_classes_c
                    )

                    metrics_c['miou'] += miou_c
                    metrics_c['dice'] += dice_c
                    metrics_c['prec'] += prec_c
                    metrics_c['rec'] += rec_c
                    metrics_c['f1'] += f1_c
                    metrics_c['count'] += 1

                    if num_classes_c == 2:
                        probs_c = torch.softmax(out_c, dim=1)[:, 1]
                        auc_c = utils.auc_score(probs_c.cpu(), (gt_c == 1).long().cpu())
                        if auc_c is not None:
                            metrics_c['auc'] += auc_c
                            metrics_c['count_auc'] += 1

    def _summarise(head_name: str, m: dict):
        if m['count'] == 0:
            logging.info(f'No ground truth for head {head_name}, metrics not computed.')
            return
        avg_miou = m['miou'] / m['count']
        avg_dice = m['dice'] / m['count']
        avg_prec = m['prec'] / m['count']
        avg_rec = m['rec'] / m['count']
        avg_f1 = m['f1'] / m['count']
        if m['count_auc'] > 0:
            avg_auc = m['auc'] / m['count_auc']
        else:
            avg_auc = None

        msg = (f'Head {head_name} - mIoU={avg_miou:.4f}, Dice={avg_dice:.4f}, '
               f'Precision={avg_prec:.4f}, Recall={avg_rec:.4f}, F1={avg_f1:.4f}')
        if avg_auc is not None:
            msg += f', AUC={avg_auc:.4f}'
        logging.info(msg)
        print(msg)

    _summarise('A', metrics_a)
    _summarise('B', metrics_b)
    _summarise('C', metrics_c)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    opt = MultiHeadOptions().parse()
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    num_classes_head_a = len(opt.headA_modalities) + 1 if opt.headA_modalities else 0
    num_classes_head_b = len(opt.headB_modalities) + 1 if opt.headB_modalities else 0
    num_classes_head_c = len(opt.headC_modalities) + 1 if opt.use_headC and opt.headC_modalities else 0

    best_model_dir = os.path.join(opt.saveroot, 'best_model_multihead')
    best_model_path, best_miou = get_best_model_path(best_model_dir)
    logging.info(f'Loading best model from {best_model_path} with validation mIoU={best_miou:.4f}')

    net = MultiHeadUNetPP(
        in_channels=opt.in_channels,
        base_channels=opt.channels,
        num_classes_head_a=num_classes_head_a,
        num_classes_head_b=num_classes_head_b,
        num_classes_head_c=num_classes_head_c,
    )
    
    # Wrap FIRST, then load, because the checkpoint was saved from DataParallel
    net = torch.nn.DataParallel(net).to(device=device)
    state_dict = torch.load(best_model_path, map_location=device)
    net.load_state_dict(state_dict)

    try:
        test_net(net=net, device=device, opt=opt)
    except KeyboardInterrupt:
        logging.info('Testing interrupted by user.')
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)