import os
import sys
import logging
from typing import List, Dict

import cv2
import natsort
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from models.multihead_unetpp_perstructure import MultiBinaryHeadUNetPP
from options.perstructure_options import PerStructureOptions
import utils


def _clean_head_name(modal: str) -> str:
    """
    Convert a GT folder name like 'GT_LargeVessel' into a nicer key:
    'large_vessel' etc.
    """
    base = modal
    if base.startswith("GT_"):
        base = base[3:]
    base = base.replace("(", "").replace(")", "")
    base = base.strip().lower()
    return base


class MultiBinaryHeadDataset(Dataset):
    """
    Dataset for per-structure multi-binary-head testing.

    Same logic as in train_multihead_perstructure, but without augmentation.
    """

    def __init__(
        self,
        data_dir: str,
        data_id: List[int],
        data_size: List[int],
        input_modalities: List[str],
        binary_modalities: List[str],
        head_names: List[str],
    ):
        super().__init__()
        self.data_dir = data_dir
        self.start_id = data_id[0]
        self.end_id = data_id[1]
        self.data_size = tuple(data_size)
        self.input_modalities = input_modalities
        self.binary_modalities = binary_modalities
        self.head_names = head_names

        if self.end_id <= self.start_id:
            raise ValueError(f"Invalid data_id range: {data_id}")
        if len(self.binary_modalities) != len(self.head_names):
            raise ValueError("binary_modalities and head_names must have the same length.")

        self.modal_to_head = {
            modal: head for modal, head in zip(self.binary_modalities, self.head_names)
        }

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

        logging.info(f"MultiBinaryHead test dataset using {len(self.sample_names)} samples from {first_modal}")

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

    def _build_binary_label(self, modal: str, name: str) -> np.ndarray:
        h, w = self.data_size
        path = os.path.join(self.data_dir, modal, name)
        if not os.path.exists(path):
            logging.warning(f"Label file missing for modality {modal}: {path}, using all background.")
            return np.zeros((h, w), dtype=np.int64)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            logging.warning(f"Failed to load label image: {path}, using all background.")
            return np.zeros((h, w), dtype=np.int64)

        if img.shape[:2] != self.data_size:
            img = cv2.resize(img, self.data_size, interpolation=cv2.INTER_NEAREST)
        mask = (img > 128).astype(np.int64)
        return mask

    def __getitem__(self, index: int):
        name = self.sample_names[index]

        num_channels = len(self.input_modalities)
        h, w = self.data_size
        data = np.zeros((num_channels, h, w), dtype=np.float32)
        for i, modal in enumerate(self.input_modalities):
            data[i] = self._load_image(modal, name)

        data_tensor = torch.from_numpy(data.copy())

        labels: Dict[str, torch.Tensor] = {}
        for modal, head_name in self.modal_to_head.items():
            label_np = self._build_binary_label(modal, name)
            labels[head_name] = torch.from_numpy(label_np.copy())

        return data_tensor, labels, name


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


def visualize_and_save(mask: np.ndarray, save_path: str, class_names):
    """
    Save a coloured segmentation mask with a legend.

    Here class_names will be ['background', '<structure>'].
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


def test_net(net, device, opt, head_names):
    test_dataset = MultiBinaryHeadDataset(
        data_dir=opt.dataroot,
        data_id=opt.test_ids,
        data_size=opt.data_size,
        input_modalities=opt.input_modalities,
        binary_modalities=opt.binary_heads,
        head_names=head_names,
    )
    test_loader = DataLoader(test_dataset, batch_size=1,
                             shuffle=False, num_workers=2, pin_memory=True)

    save_root = os.path.join(opt.saveroot, 'test_perstructure')
    os.makedirs(save_root, exist_ok=True)

    metrics = pd.DataFrame(columns=['image', 'head', 'miou', 'dice', 'prec', 'rec', 'f1', 'auc'])

    net.eval()
    with torch.no_grad():
        for images, labels, name in test_loader:
            images = images.to(device=device, dtype=torch.float32)
            outputs = net(images)  # dict head_name -> [1,2,H,W]

            for head_name, out in outputs.items():
                if head_name not in labels:
                    continue
                gt = labels[head_name].to(device=device, dtype=torch.long)  # [1,H,W]

                num_classes = out.shape[1]
                pred = out.argmax(dim=1)  # [1,H,W]
                mask = pred[0].cpu().numpy()

                # save mask
                # class_names = ['background', head_name]
                # np.save(os.path.join(save_root, f'{name[0]}_{head_name}.npy'), mask)
                # visualize_and_save(
                #     mask,
                #     os.path.join(save_root, f'{name[0]}_{head_name}.png'),
                #     class_names=class_names
                # )
                #! Save binary mask only
                cv2.imwrite(os.path.join(save_root, f'{name[0]}_{head_name}.png'), (mask == head_name) * 255)

                # compute metrics
                miou = utils.cal_miou(pred.cpu(), gt.cpu(), num_classes=num_classes)
                dice = utils.dice_score(pred.cpu(), gt.cpu(),
                                        num_classes=num_classes, ignore_index=None)
                prec, rec, f1 = utils.precision_recall_f1(
                    pred.cpu(), gt.cpu(), num_classes=num_classes
                )

                # AUC: treat foreground (class 1) vs background
                probs = torch.softmax(out, dim=1)[:, 1]  # foreground prob
                auc = utils.auc_score(probs.cpu(), (gt == 1).long().cpu())

                metrics = metrics.append({
                    'image': name[0],
                    'head': head_name,
                    'miou': miou,
                    'dice': dice,
                    'prec': prec,
                    'rec': rec,
                    'f1': f1,
                    'auc': auc
                }, ignore_index=True)

            metrics_aggregated = metrics.groupby('head').aggregate({
                'miou': ['mean', 'std'],
                'dice': ['mean', 'std'],
                'prec': ['mean', 'std'],
                'rec': ['mean', 'std'],
                'f1': ['mean', 'std'],
                'auc': ['mean', 'std']
            })

            pd.to_csv(metrics, os.path.join(save_root, 'per_image_metrics.csv'), index=False)
            pd.to_csv(metrics_aggregated, os.path.join(save_root, 'per_head_metrics.csv'), index=False)
                # m['count'] += 1

                # if auc is not None:
                    # m['auc'] = auc
                    # m['count_auc'] += 1

    # summarise per head
    # for image_name, head_metrics in metrics.items():
        # if m['count'] == 0:
        #     logging.info(f'Head {head_name}: no ground truth available, metrics not computed.')
        #     print(f'Head {head_name}: no ground truth available, metrics not computed.')
        #     continue

        # for head_name, head_stat in head_metrics.items():
        #     miou += head_stat['miou']
        #     dice += head_stat['dice']
        #     prec += head_stat['prec']
        #     rec += head_stat['rec']
        #     f1 += head_stat['f1']
        #     auc += head_stat['auc']
        
        # avg_miou = m['miou'] / m['count']
        # avg_dice = m['dice'] / m['count']
        # avg_prec = m['prec'] / m['count']
        # avg_rec = m['rec'] / m['count']
        # avg_f1 = m['f1'] / m['count']

        # if m['count_auc'] > 0:
        #     avg_auc = m['auc'] / m['count_auc']
        # else:
        #     avg_auc = None


        # msg = (f'Head {head_name} - mIoU={avg_miou:.4f}, Dice={avg_dice:.4f}, '
        #        f'Precision={avg_prec:.4f}, Recall={avg_rec:.4f}, F1={avg_f1:.4f}')
        # if avg_auc is not None:
        #     msg += f', AUC={avg_auc:.4f}'
        # logging.info(msg)
        # print(msg)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    opt = PerStructureOptions().parse()
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # same head_names as in training
    head_names = [_clean_head_name(m) for m in opt.binary_heads]

    best_model_dir = os.path.join(opt.saveroot, 'best_model_perstructure')
    best_model_path, best_miou = get_best_model_path(best_model_dir)
    logging.info(f'Loading best model from {best_model_path} with validation mean mIoU={best_miou:.4f}')

    net = MultiBinaryHeadUNetPP(
        in_channels=opt.in_channels,
        base_channels=opt.channels,
        head_names=head_names,
    )

    # Wrap FIRST, then load, because checkpoint was saved from DataParallel
    net = torch.nn.DataParallel(net).to(device=device)
    state_dict = torch.load(best_model_path, map_location=device)
    net.load_state_dict(state_dict)

    try:
        test_net(net=net, device=device, opt=opt, head_names=head_names)
    except KeyboardInterrupt:
        logging.info('Testing interrupted by user.')
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)
