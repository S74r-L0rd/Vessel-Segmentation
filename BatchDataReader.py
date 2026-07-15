import logging
import os
import time
from matplotlib.pyplot import plot
import natsort
from torch.utils.data.dataset import Dataset
import torch
import numpy as np
import cv2
from torchvision import transforms
import torchvision.transforms as T
from skimage import transform
from skimage.util import random_noise
from PIL import Image, ImageDraw
import random

# Custom transform for Gaussian noise
class AddGaussianNoise:
    def __init__(self, mean=0.0, sigma=20.0):
        self.mean = mean
        self.sigma = sigma
    
    def __call__(self, img):
        img = img.convert('RGB')
        img_np = np.array(img).astype(np.float32)
        # Generate Gaussian noise
        noise = np.random.normal(self.mean, self.sigma, img_np.shape)
        img_np = img_np + noise
        # Clip values to valid range [0, 255]
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np)

# Custom transform to add artifact lines (mimicking scanning errors)
class AddArtifactLines:
    def __init__(self, max_lines=3, line_width=20, base_color=(0, 0, 0), blur_sigma=2.5):
        self.max_lines = max_lines  # Max number of lines (1–3)
        self.line_width = line_width  # Thicker lines
        self.base_color = base_color  # Black for artifacts
        self.blur = transforms.GaussianBlur(kernel_size=7, sigma=blur_sigma)  # Blur for lines
    
    def __call__(self, img):
        # Convert to RGBA for transparency
        img = img.convert('RGBA')
        width, height = img.size
        
        # Create transparent overlay for drawing lines
        overlay = Image.new('RGBA', (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        # Randomly decide number of lines (1–3)
        num_lines = np.random.randint(1, self.max_lines + 1)
        # Randomly decide if lines include both horizontal and vertical for crossed table
        has_crossed = np.random.choice([True, False], p=[0.5, 0.5])
        
        if has_crossed and num_lines >= 2:
            # Ensure at least one horizontal and one vertical line for crossed table
            orientations = ['horizontal', 'vertical']
            np.random.shuffle(orientations)
            orientations = orientations[:num_lines]
            if len(orientations) < num_lines:
                orientations += [np.random.choice(['horizontal', 'vertical']) for _ in range(num_lines - len(orientations))]
        else:
            # Random orientations
            orientations = [np.random.choice(['horizontal', 'vertical']) for _ in range(num_lines)]
        
        for orientation in orientations:
            # Randomly choose line style: solid or dotted
            is_dotted = np.random.choice([True, False], p=[0.5, 0.5])
            # Random base opacity for the line (50%–100%)
            base_alpha = np.random.randint(128, 255)
            
            if orientation == 'horizontal':
                y = np.random.randint(0, height)
                if is_dotted:
                    # Draw dotted line with varying opacity within segments
                    segment_length = 20
                    gap_length = 10
                    x = 0
                    while x < width:
                        x_end = min(x + segment_length, width)
                        # Gradient opacity within segment
                        for x_seg in range(x, x_end):
                            alpha = int(base_alpha * (1 - (x_seg - x) / segment_length))
                            alpha = max(128, min(alpha, 255))
                            draw.line((x_seg, y, x_seg + 1, y), fill=self.base_color + (alpha,), width=self.line_width)
                        x += segment_length + gap_length
                else:
                    # Draw solid line with gradient opacity
                    for x in range(width):
                        alpha = int(base_alpha * (1 - x / width))
                        alpha = max(128, min(alpha, 255))
                        draw.line((x, y, x + 1, y), fill=self.base_color + (alpha,), width=self.line_width)
            else:
                x = np.random.randint(0, width)
                if is_dotted:
                    # Draw dotted line with varying opacity
                    segment_length = 20
                    gap_length = 10
                    y = 0
                    while y < height:
                        y_end = min(y + segment_length, height)
                        for y_seg in range(y, y_end):
                            alpha = int(base_alpha * (1 - (y_seg - y) / segment_length))
                            alpha = max(128, min(alpha, 255))
                            draw.line((x, y_seg, x, y_seg + 1), fill=self.base_color + (alpha,), width=self.line_width)
                        y += segment_length + gap_length
                else:
                    # Draw solid line with gradient opacity
                    for y in range(height):
                        alpha = int(base_alpha * (1 - y / height))
                        alpha = max(128, min(alpha, 255))
                        draw.line((x, y, x, y + 1), fill=self.base_color + (alpha,), width=self.line_width)
        
        # Composite overlay onto image
        img = Image.alpha_composite(img, overlay)
        # Convert back to RGB and apply blur
        img = img.convert('RGB')
        img = self.blur(img)
        return img
    
class CubeDataset(Dataset):
    def __init__(self, data_dir, data_id, data_size, modality, is_dataaug=True):
        # debug line
        print(f"Dataset looking for files in: {os.path.abspath(data_dir)}")

        self.is_dataaug = is_dataaug
        self.data_size = data_size
        self.modality = modality
        self.n_augmentation = 1

        self.input_modalities = modality[:-1]  # All but the last modality are inputs
        self.label_modality = modality[-1]    # Last modality is the single label
        logging.info(f"Input modalities: {self.input_modalities}")
        logging.info(f"Label modality: {self.label_modality}")
        
        self.datasetlist = {'data': {}, 'label': {}}
        file_counts = []

        # Load input modalities
        for modal in self.input_modalities:
            self.datasetlist['data'][modal] = {}
            imglist = os.listdir(os.path.join(data_dir, modal))
            imglist = natsort.natsorted(imglist)
            imglist = [f for f in imglist if f.lower().endswith(('.tif', '.png', '.bmp', '.jpg'))]
            logging.info(f"Modality {modal}: {len(imglist)} files (first few: {imglist[:5]})")
            # Slice within valid range
            start, end = data_id[0], min(data_id[1], len(imglist))
            logging.info(f"Modality {modal} range: [{start}, {end})")
            if end <= start:
                raise ValueError(f"No valid images for modality {modal} in range [{data_id[0]}, {data_id[1]})")
            for img in imglist[start:end]:
                imgadress = os.path.join(data_dir, modal, img)
                self.datasetlist['data'][modal][img] = imgadress
            file_counts.append(len(self.datasetlist['data'][modal]))

        # Load label modality
        self.datasetlist['label'][self.label_modality] = {}
        imglist = os.listdir(os.path.join(data_dir, self.label_modality))
        imglist = natsort.natsorted(imglist)
        imglist = [f for f in imglist if f.lower().endswith(('.tif', '.png', '.bmp', '.jpg'))]
        logging.info(f"Label modality {self.label_modality}: {len(imglist)} files (first few: {imglist[:5]})")
        start, end = data_id[0], min(data_id[1], len(imglist))
        logging.info(f"Label modality range: [{start}, {end})")
        if end <= start:
            raise ValueError(f"No valid labels for modality {self.label_modality} in range [{data_id[0]}, {data_id[1]})")
        for img in imglist[start:end]:
            labeladdress = os.path.join(data_dir, self.label_modality, img)
            self.datasetlist['label'][self.label_modality][img] = labeladdress
        file_counts.append(len(self.datasetlist['label'][self.label_modality]))

        # Ensure consistent number of files across modalities
        self.datanum = min(file_counts)
        logging.info(f"File counts per modality: {file_counts}")
        logging.info(f"Dataset size (datanum): {self.datanum}")
        if not all(count == self.datanum for count in file_counts):
            logging.warning(f"Inconsistent file counts across modalities: {file_counts}. Using {self.datanum} samples.")

        # Ensure sample_names matches the minimum number of valid files
        self.sample_names = list(self.datasetlist['data'][self.input_modalities[0]].keys())[:self.datanum]
        logging.info(f"Sample names (first few): {self.sample_names[:5]}")
        if len(self.sample_names) != self.datanum:
            raise ValueError(f"Sample names length {len(self.sample_names)} does not match datanum {self.datanum}")
        
        # Verify filename consistency across modalities
        for modal in self.input_modalities[1:]:
            modal_filenames = list(self.datasetlist['data'][modal].keys())[:self.datanum]
            if modal_filenames != self.sample_names:
                raise ValueError(f"Filenames for modality {modal} ({modal_filenames[:5]}) do not match first modality ({self.sample_names[:5]})")
        label_filenames = list(self.datasetlist['label'][self.label_modality].keys())[:self.datanum]
        if label_filenames != self.sample_names:
            raise ValueError(f"Label filenames ({label_filenames[:5]}) do not match first input modality ({self.sample_names[:5]})")

    def __getitem__(self, index):
        data = np.zeros((len(self.input_modalities), self.data_size[0], self.data_size[1]), dtype=np.float32)
        label = np.zeros((self.data_size[0], self.data_size[1]), dtype=np.float32)
        name = self.sample_names[index]

        # Load and resize inputs
        for i, modal in enumerate(self.input_modalities):
            img_name = list(self.datasetlist['data'][modal])[index]
            img = cv2.imread(self.datasetlist['data'][modal][img_name], cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Failed to load image: {self.datasetlist['data'][modal][img_name]}")
            if img.shape[:2] != tuple(self.data_size):
                img = cv2.resize(img, tuple(self.data_size), interpolation=cv2.INTER_LINEAR)
            data[i, :, :] = img.astype(np.float32) / 255.0

        # Load and resize label
        label_name = list(self.datasetlist['label'][self.label_modality])[index]
        label_img = cv2.imread(self.datasetlist['label'][self.label_modality][label_name], cv2.IMREAD_GRAYSCALE)
        if label_img is None:
            raise ValueError(f"Failed to load label: {self.datasetlist['label'][self.label_modality][label_name]}")
        if label_img.shape[:2] != tuple(self.data_size):
            label_img = cv2.resize(label_img, tuple(self.data_size), interpolation=cv2.INTER_NEAREST)
        label[:, :] = (label_img > 128).astype(np.float32)

        if self.is_dataaug:
            data, label = self.augmentation(data, label)

        data = torch.from_numpy(np.ascontiguousarray(data))
        label = torch.from_numpy(np.ascontiguousarray(label))

        return data, label, name

    def __len__(self):
        return self.datanum

    # Image augmentation
    def augmentation(self, image, annotation):
        # Gaussian Blur (use random here for randomly pick some images to apply only):
        if torch.randint(0, self.n_augmentation, (1,)).item() == 0:
            gaussian_blur = transforms.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))
            for i in range(image.shape[0]):
                img_pil = Image.fromarray((image[i, :, :] * 255.0).astype(np.uint8))
                img_pil = img_pil.convert('L')
                img_pil = gaussian_blur(img_pil)
                image[i, :, :] = np.array(img_pil).astype(np.float32) / 255.0
                
        # depends on dataset to choose what augmentation technique to use
        # # Rotate
        # if torch.randint(0, self.n_augmentation, (1,)).item() == 0:
        #     angle = torch.randint(-30, 30, (1,)).item()
        #     for i in range(image.shape[0]):
        #         image[i, :, :] = transform.rotate(image[i, :, :], angle)
        #     annotation[:, :] = transform.rotate(annotation[:, :], angle)

        # # Flipud
        # if torch.randint(0, self.n_augmentation, (1,)).item() == 0:
        #     for i in range(image.shape[0]):
        #         image[i, :, :] = np.flipud(image[i, :, :])
        #     annotation[:, :] = np.flipud(annotation[:, :])

        # # Fliplr
        # if torch.randint(0, self.n_augmentation, (1,)).item() == 0:
        #     for i in range(image.shape[0]):
        #         image[i, :, :] = np.fliplr(image[i, :, :])
        #     annotation[:, :] = np.fliplr(annotation[:, :])

        # # Add Gaussian noise using AddGaussianNoise
        # if torch.randint(0, self.n_augmentation, (1,)).item() == 0:
        #     gauss_noise = AddGaussianNoise(mean=0.0, sigma=35.0)
        #     for i in range(image.shape[0]):
        #         img_pil = Image.fromarray(image[i, :, :].astype(np.uint8))
        #         img_pil = gauss_noise(img_pil)
        #         img_pil = img_pil.convert('L')  # Ensure grayscale
        #         image[i, :, :] = np.array(img_pil).astype(np.float32)

        # # Add artifact lines using AddArtifactLines
        # if torch.randint(0, self.n_augmentation, (1,)).item() == 0:
        #     r = random.randint(1, 2)  # 1 for black lines, 2 for white lines
        #     if r == 1:
        #         artifact_lines = AddArtifactLines(max_lines=3, line_width=20, base_color=(0, 0, 0), blur_sigma=2.5)
        #     else:
        #         artifact_lines = AddArtifactLines(max_lines=3, line_width=20, base_color=(255, 255, 255), blur_sigma=2.5)
        #     for i in range(image.shape[0]):
        #         img_pil = Image.fromarray(image[i, :, :].astype(np.uint8))
        #         img_pil = artifact_lines(img_pil)
        #         img_pil = img_pil.convert('L')  # Convert back to grayscale
        #         image[i, :, :] = np.array(img_pil).astype(np.float32)

        return image, annotation