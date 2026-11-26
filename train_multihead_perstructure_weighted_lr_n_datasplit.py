import os
import logging
import sys
from typing import List, Dict

import cv2
import natsort
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from prefetch_generator import BackgroundGenerator
from torchsummary import summary

from models.multihead_unetpp_perstructure import MultiBinaryHeadUNetPP
from options.perstructure_options import PerStructureOptions
import utils
from datetime import datetime

def _clean_head_name(modal: str) -> str:
    """
    Convert a GT folder name like 'GT_LargeVessel' into a nicer key:
    'large_vessel' etc. This is only used as an internal identifier.
    """
    base = modal
    if base.startswith("GT_"):
        base = base[3:]
    base = base.replace("(", "").replace(")", "")
    base = base.strip().lower()
    return base

# From OCTA 500 GT Labels, where area counts foreground pixels as 1 and others as 0
# Average area for GT_Artery: 5519.306
# Average area for GT_Capillary: 50743.804
# Average area for GT_FAZ: 2533.206
# Average area for GT_LargeVessel: 11291.77
# Average area for GT_Vein: 5593.496

# Average weight for GT_Artery: 50743.804 / 5519.306 ~= 9.2
# Average weight for GT_Capillary: 50743.804 / 50743.804 = 1.0
# Average weight for GT_FAZ: 50743.804 / 2533.206 ~= 20.0
# Average weight for GT_LargeVessel: 50743.804 / 11291.77 ~= 4.5
# Average weight for GT_Vein: 50743.804 / 5593.496 ~= 9.1

# Higher weight to smaller structures
HEAD_WEIGHT = {
    "largevessel": 4.5,
    "capillary": 1.0,
    "faz": 20.0,
    "artery": 9.2,
    "vein": 9.1
}
    
class MultiBinaryHeadDataset(Dataset):
    """
    Dataset for per-structure multi-binary-head training.

    - Inputs: multiple OCTA modalities, stacked as channels.
    - Labels: for each head (structure), a binary mask (0=background, 1=structure)
      built from the corresponding GT_xxx folder.

    It expects the same file names to exist in each input modality folder and
    in each GT folder listed in binary_heads.
    """

    def __init__(
        self,
        data_dir: str,
        data_id: List[int],
        data_size: List[int],
        input_modalities: List[str],
        binary_modalities: List[str],
        head_names: List[str],
        is_dataaug: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.start_id = data_id[0]
        self.end_id = data_id[1]
        self.data_size = tuple(data_size)
        self.input_modalities = input_modalities
        self.binary_modalities = binary_modalities
        self.head_names = head_names
        self.is_dataaug = is_dataaug

        logging.info(f"[START] Starting at {datetime.now()}")

        # sanity
        if self.end_id <= self.start_id:
            raise ValueError(f"Invalid data_id range: {data_id}")
        if len(self.binary_modalities) != len(self.head_names):
            raise ValueError("binary_modalities and head_names must have the same length.")

        # define mapping: GT folder -> head key
        self.modal_to_head = {
            modal: head for modal, head in zip(self.binary_modalities, self.head_names)
        }

        # use first input modality to define the sample list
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

        logging.info(f"MultiBinaryHead dataset using {len(self.sample_names)} samples from {first_modal}")
 
        # optional checks
        self._check_modalities_exist(self.input_modalities)
        self._check_modalities_exist(self.binary_modalities)

    def _check_modalities_exist(self, modalities: List[str]) -> None:
        for modal in modalities:
            if not modal:
                continue
            modal_dir = os.path.join(self.data_dir, modal)
            if not os.path.isdir(modal_dir):
                logging.warning(f"Expected modality folder not found: {modal_dir}")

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
        """
        Build a binary 0/1 mask from a GT_xxx folder.

        If the file is missing or fails to load, use an all-background mask,
        but log a warning.
        """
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

        # input tensor [C, H, W]
        num_channels = len(self.input_modalities)
        h, w = self.data_size
        data = np.zeros((num_channels, h, w), dtype=np.float32)
        for i, modal in enumerate(self.input_modalities):
            data[i] = self._load_image(modal, name)

        data_tensor = torch.from_numpy(data.copy())

        # labels: dict head_name -> [H,W] tensor
        labels: Dict[str, torch.Tensor] = {}
        for modal, head_name in self.modal_to_head.items():
            label_np = self._build_binary_label(modal, name)
            labels[head_name] = torch.from_numpy(label_np.copy())

        # (optional) add data augmentation here if needed in the future

        return data_tensor, labels, name


def create_dataloaders(opt, head_names):
    """
    Create training and validation dataloaders for the per-structure model.
    """
    train_dataset = MultiBinaryHeadDataset(
        data_dir=opt.dataroot,
        data_id=opt.train_ids,
        data_size=opt.data_size,
        input_modalities=opt.input_modalities,
        binary_modalities=opt.binary_heads,
        head_names=head_names,
        is_dataaug=True,
    )

    # valid_dataset = MultiBinaryHeadDataset(
    #     data_dir=opt.dataroot,
    #     data_id=opt.val_ids,
    #     data_size=opt.data_size,
    #     input_modalities=opt.input_modalities,
    #     binary_modalities=opt.binary_heads,
    #     head_names=head_names,
    #     is_dataaug=False,
    # )

    train_subset, valid_subset = random_split(train_dataset, [int(len(train_dataset)*0.8), len(train_dataset) - int(len(train_dataset)*0.8)], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_subset, batch_size=opt.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_subset, batch_size=1,
                              shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, valid_loader


def train_net(net: nn.Module, device: torch.device, opt, head_names):
    """
    Training loop for the per-structure multi-binary-head model.
    Each head is a 2-class segmentation (background vs structure).
    """
    best_valid_miou_weighted = 0.0
    best_model_save_path = os.path.join(opt.saveroot, 'best_model_perstructure')
    os.makedirs(best_model_save_path, exist_ok=True)

    train_loader, valid_loader = create_dataloaders(opt, head_names)
    logging.info(f"Train set size: {len(train_loader.dataset)}, selected_ids {train_loader.dataset.indices} "
                 f"Val set size: {len(valid_loader.dataset)}, selected_ids {valid_loader.dataset.indices}")

    # Single CE loss, shared by all heads (2 classes each).
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(net.parameters(), lr=opt.lr, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=8, threshold=1e-4
    )

    for epoch in range(1, opt.num_epochs + 1):
        if epoch < 30:
            scheduler.threshold = 1e-4 # Warming up, all small improvements count
        elif epoch < 50:
            scheduler.threshold = 1e-3 # Only 10x improvement is counted as significant
        else:
            scheduler.threshold = 3e-3 # Only 30x improvement is counted as significant

        net.train()
        epoch_loss = 0.0
        epoch_miou = 0.0
        epoch_miou_weighted = 0.0
        epoch_miou_per_head = {head_name: 0.0 for head_name in head_names}
        num_batches = 0

        pbar = BackgroundGenerator(train_loader)
        for images, labels, names in pbar:
            images = images.to(device=device, dtype=torch.float32)

            outputs = net(images)  # dict: head_name -> [B,2,H,W]

            loss = 0.0
            batch_miou = 0.0
            batch_miou_weighted = 0.0
            batch_miou_per_head = {head_name: 0.0 for head_name in head_names}
            heads_count_with_gt = 0
            heads_sum_with_gt = 0.0

            for head_name, out in outputs.items():
                if head_name not in labels:
                    continue
                gt = labels[head_name].to(device=device, dtype=torch.long)  # [B,H,W]
                weight = HEAD_WEIGHT[head_name]
                
                # Loss with per-head weighting
                loss_head = criterion(out, gt) * weight
                loss = loss + loss_head
                heads_sum_with_gt += weight

                with torch.no_grad():
                    pred = out.argmax(dim=1)  # [B,H,W]
                    miou = utils.cal_miou(pred.cpu(), gt.cpu(), num_classes=2)
                    batch_miou += miou
                    batch_miou_weighted += miou * weight
                    batch_miou_per_head[head_name] += miou
                    heads_count_with_gt += 1

            if heads_count_with_gt == 0:
                # no labels at all, skip
                continue

            # Normalize loss by sum of weights for gradient scale
            loss = loss / heads_sum_with_gt
            
            batch_miou = batch_miou / heads_count_with_gt
            batch_miou_weighted = batch_miou_weighted / heads_sum_with_gt

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_miou += batch_miou
            epoch_miou_weighted += batch_miou_weighted
            for head_name in head_names:
                epoch_miou_per_head[head_name] += batch_miou_per_head[head_name]
            num_batches += 1

        avg_loss = epoch_loss / max(1, num_batches)
        avg_miou = epoch_miou / max(1, num_batches)
        avg_miou_weighted = epoch_miou_weighted / max(1, num_batches)
        avg_miou_per_head = {}
        for head_name in head_names:
            avg_miou_per_head[head_name] = epoch_miou_per_head[head_name] / max(1, num_batches)
        logging.info(f'[TRAIN] Epoch {epoch}: loss={avg_loss:.4f}, mean_mIoU_all_heads={avg_miou:.4f}, mean_mIoU_weighted={avg_miou_weighted:.4f}, mean_mIoU_per_head={avg_miou_per_head}')

        # validation: mean mIoU across heads
        # validation: loss, mean mIoU, and per-head mIoU
        val_loss = 0.0
        val_miou = 0.0
        val_miou_weighted = 0.0
        val_miou_per_head = {h: 0.0 for h in head_names}
        val_batches = 0
        net.eval()
        with torch.no_grad():
            for images, labels, names in BackgroundGenerator(valid_loader):
                images = images.to(device=device, dtype=torch.float32)
                outputs = net(images)

                batch_loss = 0.0
                batch_miou = 0.0
                batch_miou_weighted = 0.0
                heads_count_with_gt = 0
                heads_sum_with_gt = 0.0
                for head_name, out in outputs.items():
                    if head_name not in labels:
                        continue
                    gt = labels[head_name].to(device=device, dtype=torch.long)
                    weight = HEAD_WEIGHT[head_name]

                    batch_loss = batch_loss + criterion(out, gt) * weight

                    pred = out.argmax(dim=1)
                    miou = utils.cal_miou(pred.cpu(), gt.cpu(), num_classes=2)
                    batch_miou += miou
                    batch_miou_weighted += miou * weight
                    val_miou_per_head[head_name] += miou
                    heads_sum_with_gt += weight
                    heads_count_with_gt += 1

                if heads_count_with_gt > 0:
                    val_loss += (batch_loss / heads_sum_with_gt).item()
                    val_miou += batch_miou / heads_count_with_gt
                    val_miou_weighted += batch_miou_weighted / heads_sum_with_gt
                    val_batches += 1

        avg_val_loss = val_loss / max(1, num_batches)
        avg_val_miou = val_miou / max(1, num_batches)
        avg_val_miou_weighted = val_miou_weighted / max(1, num_batches)
        avg_val_miou_per_head = {}
        for head_name in head_names:
            avg_val_miou_per_head[head_name] = val_miou_per_head[head_name] / max(1, num_batches)
        logging.info(f'[VALID] Epoch {epoch}: val_loss={avg_val_loss:.4f}, val_mean_mIoU_all_heads={avg_val_miou:.4f}, val_mean_mIoU_weighted={avg_val_miou_weighted:.4f}, val_mean_mIoU_per_head={avg_val_miou_per_head}')

        # track best model based on mean mIoU across heads
        if avg_val_miou_weighted > best_valid_miou_weighted:
            best_valid_miou_weighted = avg_val_miou_weighted

            # clear previous best model folders
            for folder in os.listdir(best_model_save_path):
                full = os.path.join(best_model_save_path, folder)
                if os.path.isdir(full):
                    for f in os.listdir(full):
                        os.remove(os.path.join(full, f))
                    os.rmdir(full)

            best_folder = os.path.join(best_model_save_path, f'{best_valid_miou_weighted:.6f}')
            os.makedirs(best_folder, exist_ok=True)
            best_model_file = os.path.join(best_folder, f'{epoch}.pth')
            torch.save(net.state_dict(), best_model_file)
            logging.info(f'New best model saved: {best_model_file}')

        scheduler.step(avg_val_miou_weighted)
        logging.info(f'[STEP] Epoch {epoch} ({datetime.now()}, Last best tracked value: {scheduler.best}, Current value: {avg_val_miou_weighted}, Bad epochs {scheduler.num_bad_epochs} times with threshold {scheduler.threshold}, Next learning rate: {scheduler.get_last_lr()}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    opt = PerStructureOptions().parse()

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    # Head names derived from GT folder names
    head_names = [_clean_head_name(m) for m in opt.binary_heads]

    net = MultiBinaryHeadUNetPP(
        in_channels=opt.in_channels,
        base_channels=opt.channels,
        head_names=head_names,
    )

    # Optional: load pretrained weights (for example from your previous model)
    if opt.load and isinstance(opt.load, str) and opt.load.lower() != 'false':
        logging.info(f'Loading pretrained weights from {opt.load}')
        state_dict = torch.load(opt.load, map_location=device)
        # strict=False so we can reuse backbone even if heads differ
        net.load_state_dict(state_dict, strict=False)

    logging.info('Model summary:')
    try:
        # Move model to device before generating summary
        net.to(device=device)
        summary(net, (opt.in_channels, opt.data_size[0], opt.data_size[1]), device=str(device))
    except Exception as e:
        logging.warning(f'Could not generate summary: {e}')

    net = torch.nn.DataParallel(net)  # Already on device, don't move again

    try:
        train_net(net=net, device=device, opt=opt, head_names=head_names)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), 'INTERRUPTED_PERSTRUCTURE.pth')
        logging.info('Training interrupted, model saved.')
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)
