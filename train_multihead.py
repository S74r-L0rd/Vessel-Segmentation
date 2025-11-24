import os
import logging
import sys
from typing import List, Optional

import cv2
import natsort
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from prefetch_generator import BackgroundGenerator
from torchsummary import summary

from models.multihead_unetpp import MultiHeadUNetPP
from options.multihead_options import MultiHeadOptions
import utils


class MultiHeadCubeDataset(Dataset):
    """
    Dataset for multi head training.

    It expects the same file names to exist in each modality folder.

    Input modalities and label modalities are passed explicitly.
    Labels for a head are constructed as a single integer mask:
        0 = background
        1..N = classes built from the provided label modalities in order.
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
        is_dataaug: bool = False,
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
        self.is_dataaug = is_dataaug

        if self.end_id <= self.start_id:
            raise ValueError(f"Invalid data_id range: {data_id}")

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

        logging.info(f"MultiHead dataset using {len(self.sample_names)} samples from {first_modal}")

        # optional sanity checks
        self._check_modalities_exist(self.input_modalities)
        self._check_modalities_exist(self.headA_modalities)
        self._check_modalities_exist(self.headB_modalities)
        self._check_modalities_exist(self.headC_modalities)

    def _check_modalities_exist(self, modalities: List[str]) -> None:
        for modal in modalities:
            modal_dir = os.path.join(self.data_dir, modal)
            if not modal_dir or modal == '':
                continue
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

    def _build_multiclass_label(self, modalities: List[str], name: str) -> Optional[np.ndarray]:
        if not modalities:
            return None
        h, w = self.data_size
        label = np.zeros((h, w), dtype=np.int64)  # 0 is background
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

        # input tensor [C, H, W]
        num_channels = len(self.input_modalities)
        h, w = self.data_size
        data = np.zeros((num_channels, h, w), dtype=np.float32)
        for i, modal in enumerate(self.input_modalities):
            data[i] = self._load_image(modal, name)

        # labels for each head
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

        """########################### Only for ROSE-1 Pre-training ###########################"""
        """
        data_tensor = torch.from_numpy(data.copy())

        # Head A: real label if available
        label_a_tensor = torch.from_numpy(label_a.copy()) if label_a is not None else torch.empty(0, dtype=torch.long)

        # Head B/C: if there are no modalities (e.g. ROSE-1 pretraining),
        # return empty tensors instead of None so DataLoader can collate.
        if label_b is not None:
            label_b_tensor = torch.from_numpy(label_b.copy())
        else:
            label_b_tensor = torch.empty(0, dtype=torch.long)

        if label_c is not None:
            label_c_tensor = torch.from_numpy(label_c.copy())
        else:
            label_c_tensor = torch.empty(0, dtype=torch.long)

        """
        """########################### Block ends here ###########################"""
        
        return data_tensor, label_a_tensor, label_b_tensor, label_c_tensor, name


def create_dataloaders(opt):
    """Create training and validation dataloaders for the multi head model."""
    train_dataset = MultiHeadCubeDataset(
        data_dir=opt.dataroot,
        data_id=opt.train_ids,
        data_size=opt.data_size,
        input_modalities=opt.input_modalities,
        headA_modalities=opt.headA_modalities,
        headB_modalities=opt.headB_modalities,
        headC_modalities=opt.headC_modalities if opt.use_headC else [],
        is_dataaug=True,
    )
    valid_dataset = MultiHeadCubeDataset(
        data_dir=opt.dataroot,
        data_id=opt.val_ids,
        data_size=opt.data_size,
        input_modalities=opt.input_modalities,
        headA_modalities=opt.headA_modalities,
        headB_modalities=opt.headB_modalities,
        headC_modalities=opt.headC_modalities if opt.use_headC else [],
        is_dataaug=False,
    )

    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=1,
                              shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, valid_loader


def train_net(net: nn.Module, device: torch.device, opt):
    best_valid_miou = 0.0
    # model_save_path = os.path.join(opt.saveroot, 'checkpoints_multihead')
    best_model_save_path = os.path.join(opt.saveroot, 'best_model_multihead')
    # os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(best_model_save_path, exist_ok=True)

    train_loader, valid_loader = create_dataloaders(opt)
    logging.info(f"Train set size: {len(train_loader.dataset)}, "
                 f"Val set size: {len(valid_loader.dataset)}")

    # Cross entropy loss per head
    criterion_a = nn.CrossEntropyLoss() if opt.headA_modalities else None
    criterion_b = nn.CrossEntropyLoss() if opt.headB_modalities else None
    criterion_c = nn.CrossEntropyLoss() if opt.use_headC and opt.headC_modalities else None

    optimizer = torch.optim.Adam(net.parameters(), lr=opt.lr, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )

    for epoch in range(1, opt.num_epochs + 1):
        net.train()
        epoch_loss = 0.0
        epoch_miou_a = 0.0
        epoch_miou_b = 0.0
        num_batches = 0

        pbar = BackgroundGenerator(train_loader)
        for images, label_a, label_b, label_c, names in pbar:
            images = images.to(device=device, dtype=torch.float32)

            out_a, out_b, out_c = net(images)

            loss = 0.0
            if criterion_a is not None and label_a is not None:
                label_a = label_a.to(device=device, dtype=torch.long)
                loss_a = criterion_a(out_a, label_a)
                loss = loss + loss_a
            if criterion_b is not None and label_b is not None:
                label_b = label_b.to(device=device, dtype=torch.long)
                loss_b = criterion_b(out_b, label_b)
                loss = loss + loss_b
            if criterion_c is not None and label_c is not None and out_c is not None:
                label_c = label_c.to(device=device, dtype=torch.long)
                loss_c = criterion_c(out_c, label_c)
                loss = loss + loss_c

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

            # quick mIoU on head A and B for logging
            with torch.no_grad():
                if label_a is not None and out_a is not None:
                    pred_a = out_a.argmax(dim=1)  # [B, H, W]
                    miou_a = utils.cal_miou(pred_a.cpu(), label_a.cpu(),
                                            num_classes=out_a.shape[1])
                    epoch_miou_a += miou_a
                if label_b is not None and out_b is not None:
                    pred_b = out_b.argmax(dim=1)
                    miou_b = utils.cal_miou(pred_b.cpu(), label_b.cpu(),
                                            num_classes=out_b.shape[1])
                    epoch_miou_b += miou_b

        avg_loss = epoch_loss / max(1, num_batches)
        avg_miou_a = epoch_miou_a / max(1, num_batches)
        avg_miou_b = epoch_miou_b / max(1, num_batches)

        logging.info(f'Epoch {epoch}: loss={avg_loss:.4f}, '
                     f'mIoU_headA={avg_miou_a:.4f}, mIoU_headB={avg_miou_b:.4f}')

        # validation on head A (as main metric)
        val_miou = 0.0
        val_batches = 0
        net.eval()
        with torch.no_grad():
            for images, label_a, label_b, label_c, names in BackgroundGenerator(valid_loader):
                images = images.to(device=device, dtype=torch.float32)
                out_a, out_b, out_c = net(images)

                if label_a is not None and out_a is not None:
                    label_a = label_a.to(device=device, dtype=torch.long)
                    pred_a = out_a.argmax(dim=1)
                    miou_a = utils.cal_miou(pred_a.cpu(), label_a.cpu(),
                                            num_classes=out_a.shape[1])
                    val_miou += miou_a
                    val_batches += 1

        avg_val_miou = val_miou / max(1, val_batches)
        logging.info(f'Epoch {epoch}: validation mIoU (head A) = {avg_val_miou:.4f}')

        # save checkpoint
        # torch.save(net.state_dict(), os.path.join(model_save_path, f'{epoch}.pth'))
        # logging.info(f'Checkpoint {epoch} saved.')

        # track best model (same folder structure style as Vincent)
        if avg_val_miou > best_valid_miou:
            best_valid_miou = avg_val_miou

            # clear previous best model folders
            for folder in os.listdir(best_model_save_path):
                full = os.path.join(best_model_save_path, folder)
                if os.path.isdir(full):
                    for f in os.listdir(full):
                        os.remove(os.path.join(full, f))
                    os.rmdir(full)

            best_folder = os.path.join(best_model_save_path, f'{best_valid_miou:.6f}')
            os.makedirs(best_folder, exist_ok=True)
            best_model_file = os.path.join(best_folder, f'{epoch}.pth')
            torch.save(net.state_dict(), best_model_file)
            logging.info(f'New best model saved: {best_model_file}')

        scheduler.step(avg_val_miou)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    opt = MultiHeadOptions().parse()

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_ids
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    num_classes_head_a = len(opt.headA_modalities) + 1 if opt.headA_modalities else 0
    num_classes_head_b = len(opt.headB_modalities) + 1 if opt.headB_modalities else 0
    num_classes_head_c = len(opt.headC_modalities) + 1 if opt.use_headC and opt.headC_modalities else 0

    net = MultiHeadUNetPP(
        in_channels=opt.in_channels,
        base_channels=opt.channels,
        num_classes_head_a=num_classes_head_a,
        num_classes_head_b=num_classes_head_b,
        num_classes_head_c=num_classes_head_c,
    )

    # ---- NEW: load pretrained weights if requested ----
    if opt.load and isinstance(opt.load, str) and opt.load.lower() != 'false':
        logging.info(f'Loading pretrained weights from {opt.load}')
        state_dict = torch.load(opt.load, map_location=device)
        net.load_state_dict(state_dict, strict=False)
        
    logging.info('Model summary:')
    try:
        summary(net, (opt.in_channels, opt.data_size[0], opt.data_size[1]))
    except Exception as e:
        logging.warning(f'Could not generate summary: {e}')

    net = torch.nn.DataParallel(net).to(device=device)

    try:
        train_net(net=net, device=device, opt=opt)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), 'INTERRUPTED_MULTIHEAD.pth')
        logging.info('Training interrupted, model saved.')
        try:
            sys.exit(0)
        except SystemExit:
            os._exit(0)