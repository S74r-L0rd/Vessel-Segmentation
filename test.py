import torch
import torch.nn as nn
import logging
import sys
import os
import numpy as np
import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from models.attentionunet import AttUNet
from torch.utils.data import Dataset, DataLoader
import utils  # Import utils for cal_miou, dice_score, auc_score

# --------- Configurable options ---------
class_names = ['Background', 'Foreground']  # For binary segmentation
colors = np.array([
    [0, 0, 0],       # Background - Black
    [255, 255, 255], # Foreground - White
], dtype=np.uint8)

class Options:
    def __init__(self):
        self.testroot = r"C:\Users\aakas\OneDrive\Documents\UWA\Maters of IT\4. McCusker Internship\Models\Vincent's_model\Dataset\OCTA500_3M\test\image"  # Directory containing test images
        self.labelroot = r"C:\Users\aakas\OneDrive\Documents\UWA\Maters of IT\4. McCusker Internship\Models\Vincent's_model\Dataset\OCTA500_3M\test\label"  # Set to directory containing ground truth labels if available
        self.saveroot = 'logs'
        self.data_size = [304, 304]  # Match training resolution
        self.n_classes = 2  # Binary segmentation
        self.in_channels = 3  # Adjust based on training (1 for grayscale, 3 for RGB)
        self.channels = 128
        self.gpu_ids = '0'

opt = Options()

class CubeDataset(Dataset):
    def __init__(self, data_dir, label_dir=None, data_size=(400, 400), modality=None, is_dataaug=False):
        self.data_size = data_size
        self.label_dir = label_dir
        # Load image paths
        self.image_paths = [
            os.path.join(data_dir, fname)
            for fname in os.listdir(data_dir)
            if fname.lower().endswith(('.tif', '.png', '.bmp', '.jpg'))
        ]
        self.image_names = [os.path.basename(p) for p in self.image_paths]
        # Load label paths if provided
        self.label_paths = []
        if label_dir:
            self.label_paths = [
                os.path.join(label_dir, fname)
                for fname in self.image_names
                if os.path.exists(os.path.join(label_dir, fname))
            ]
            if len(self.label_paths) != len(self.image_paths):
                logging.warning(f"Mismatch: {len(self.label_paths)} labels found for {len(self.image_paths)} images")

    def __getitem__(self, index):
        # Load image
        img_path = self.image_paths[index]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE if opt.in_channels == 1 else cv2.IMREAD_COLOR)
        if img is None:
            logging.error(f"Failed to load image: {img_path}")
            raise ValueError(f"Failed to load image: {img_path}")
        img = cv2.resize(img, tuple(self.data_size), interpolation=cv2.INTER_LINEAR)
        if opt.in_channels == 1:
            img = img[np.newaxis, :, :]  # [1, H, W]
        else:
            img = img.transpose(2, 0, 1)  # [C, H, W]
        img = torch.from_numpy(img).float() / 255.0  # Normalize to [0, 1]

        # Load label if available
        label = None
        if self.label_dir and index < len(self.label_paths):
            label_path = self.label_paths[index]
            label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            if label is None:
                logging.warning(f"Failed to load label: {label_path}")
            else:
                label = cv2.resize(label, tuple(self.data_size), interpolation=cv2.INTER_NEAREST)
                label = (label > 128).astype(np.uint8)  # Binary label (0 or 1)
                label = torch.from_numpy(label).long()

        return img, label, self.image_names[index]

    def __len__(self):
        return len(self.image_paths)

def custom_collate_fn(batch):
    """
    Custom collate function to handle None labels.
    Returns a tuple of (images, labels, names) where labels may be None for some samples.
    """
    images = []
    labels = []
    names = []
    for img, label, name in batch:
        images.append(img)
        labels.append(label)
        names.append(name)
    images = torch.stack(images, dim=0)  # [B, C, H, W]
    # Keep labels as a list to allow None values; will handle in test_net
    return images, labels, names

def get_best_model_path(models_dir):
    best_miou = -1
    best_folder = None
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

def test_net(net, device):
    test_dataset = CubeDataset(
        data_dir=opt.testroot,
        label_dir=opt.labelroot,
        data_size=opt.data_size,
        modality=None,
        is_dataaug=False
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=1, collate_fn=custom_collate_fn)
    test_results = os.path.join(opt.saveroot, 'test_masks')
    test_visuals = os.path.join(opt.saveroot, 'test_visuals')
    os.makedirs(test_results, exist_ok=True)
    os.makedirs(test_visuals, exist_ok=True)
    net.eval()

    # ---- metric accumulators ----
    total_miou = 0.0
    total_dice = 0.0
    total_auc = 0.0
    valid_samples = 0          # for mIoU and Dice
    valid_auc_samples = 0      # for AUC
    images_per_folder = 300

    with torch.no_grad():
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Testing")
        for itr, (test_images, test_labels, cubenames) in pbar:
            folder_idx = itr // images_per_folder
            result_subfolder = os.path.join(test_results, f"batch_{folder_idx:03d}")
            visual_subfolder = os.path.join(test_visuals, f"batch_{folder_idx:03d}")
            os.makedirs(result_subfolder, exist_ok=True)
            os.makedirs(visual_subfolder, exist_ok=True)

            test_images = test_images.to(device=device, dtype=torch.float32)  # [1, C, H, W]
            pred = net(test_images)  # [1, 2, H, W]

            # Probabilities and hard prediction for foreground class
            pred_prob = torch.softmax(pred, dim=1)[:, 1]  # [1, H, W] foreground prob
            pred_class = (pred_prob > 0.5).long()         # [1, H, W]
            mask = pred_class[0].cpu().numpy()            # [H, W]

            # Save raw mask
            cv2.imwrite(os.path.join(result_subfolder, f"{cubenames[0]}_raw.png"), mask.astype(np.uint8))

            # ----- metrics if label is available -----
            if test_labels[0] is not None:
                test_labels_tensor = test_labels[0].to(device=device, dtype=torch.long)  # [H, W]

                # mIoU (existing)
                batch_miou = utils.cal_miou(
                    pred_class,                      # [1, H, W]
                    test_labels_tensor.unsqueeze(0), # [1, H, W]
                    num_classes=2
                )
                total_miou += batch_miou
                valid_samples += 1

                # Dice (new)
                # Assumes utils.dice_score can handle shapes [N, H, W] or [N, 1, H, W]
                batch_dice = utils.dice_score(
                    pred_class,                      # [1, H, W]
                    test_labels_tensor.unsqueeze(0)  # [1, H, W]
                )
                total_dice += batch_dice

                # AUC (new)
                # Use probabilities for foreground class
                # Assumes utils.auc_score handles [N, H, W] or [N, 1, H, W]
                batch_auc = utils.auc_score(
                    pred_prob.unsqueeze(0),          # [1, H, W]
                    test_labels_tensor.unsqueeze(0)  # [1, H, W]
                )
                if batch_auc is not None:
                    total_auc += batch_auc
                    valid_auc_samples += 1

                # Show batch metrics in progress bar
                postfix = {
                    'mIoU': f'{batch_miou:.4f}',
                    'Dice': f'{batch_dice:.4f}',
                    'image': cubenames[0]
                }
                if batch_auc is not None:
                    postfix['AUC'] = f'{batch_auc:.4f}'
                pbar.set_postfix(postfix)
            else:
                pbar.set_postfix({'image': cubenames[0]})

            # Create BGR visualization
            height, width = mask.shape
            bgr_mask = np.zeros((height, width, 3), dtype=np.uint8)
            for c in range(opt.n_classes):
                bgr_mask[mask == c] = colors[c]

            # Upscale for visualization
            mask_up = cv2.resize(mask.astype(np.uint8), (1000, 1000), interpolation=cv2.INTER_NEAREST)
            bgr_mask_up = cv2.resize(bgr_mask, (1000, 1000), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(result_subfolder, f"{cubenames[0]}_upscaled.png"), mask_up)

            # Create visualization with legend
            plt.figure(figsize=(8, 8))
            plt.imshow(cv2.cvtColor(bgr_mask_up, cv2.COLOR_BGR2RGB))
            legend_handles = [
                Line2D([0], [0], marker='s', color='w', label=class_names[c],
                       markerfacecolor=colors[c] / 255.0, markeredgecolor='black', markersize=15, linewidth=0)
                for c in range(opt.n_classes)
            ]
            plt.legend(
                handles=legend_handles,
                bbox_to_anchor=(1.05, 1),
                loc='upper left',
                borderaxespad=1,
                ncol=1,
                fontsize=12,
                frameon=True
            )
            plt.axis('off')
            plt.title(f"Segmentation: {cubenames[0]}")
            plt.savefig(os.path.join(visual_subfolder, f"{cubenames[0]}_visual.png"), bbox_inches='tight')
            plt.close()

        # ---- final averages ----
        if valid_samples > 0:
            avg_miou = total_miou / valid_samples
            avg_dice = total_dice / valid_samples
            logging.info(f"Average Test mIoU: {avg_miou:.4f}")
            logging.info(f"Average Test Dice: {avg_dice:.4f}")
            print(f"Average Test mIoU: {avg_miou:.4f}")
            print(f"Average Test Dice: {avg_dice:.4f}")

        if valid_auc_samples > 0:
            avg_auc = total_auc / valid_auc_samples
            logging.info(f"Average Test AUC: {avg_auc:.4f}")
            print(f"Average Test AUC: {avg_auc:.4f}")

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    print('----------------- Options ---------------')
    for k, v in sorted(vars(opt).items()):
        print(f'{k:>20}: {v}')
    print('----------------- End -------------------')

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    best_model_path, best_miou = get_best_model_path(os.path.join(opt.saveroot, 'best_model'))
    logging.info(f'Loading best model: {best_model_path} (mIoU={best_miou:.4f})')
    net = AttUNet(in_channels=opt.in_channels, n_classes=opt.n_classes, channels=opt.channels)
    net.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    net.to(device=device)

    try:
        test_net(net=net, device=device)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), 'INTERRUPTED.pth')
        logging.info('Saved interrupt')
        sys.exit(0)
