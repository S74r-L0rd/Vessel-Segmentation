# Vessel-Segmentation
Segmentation of capillaries, arteries, veins and foveal avascular zone (FAZ) in eyes. It includes method that is the most promising and incorporate it into the design of the Human in the Loop image annotation system.

# Model structure
Developed from the base UNET model, our model makes use of all possible input modalities ``['OCTA(OPL_BM)','OCTA(FULL)','OCTA(ILM_OPL)']`` and output channels ``['GT_LargeVessel', 'GT_Capillary', 'GT_FAZ', 'GT_Artery', 'GT_Vein']``. This is abstracted by providing 3 channels for inputs and generating 5 channels for outputs l. Ours takes a shape of [B, C=3 for input or 5 for output, H, W], whereas the Base takes [B, C=1, H, W], where B is # of images per batch and C is # of channels at the final stage.

For more reading on model structure and implementation details:
https://dev.eserica.com/notebook/post/multi-head-unet-with-tuned-scheme/

# Data structure
Our model takes 3-channel `['OCTA(OPL_BM)','OCTA(FULL)','OCTA(ILM_OPL)']` input and generates 5-channel `['GT_LargeVessel', 'GT_Capillary', 'GT_FAZ', 'GT_Artery', 'GT_Vein']` feature maps. 
The data should be organized in the following structure:
```
dataroot/
    input_modality_xxx/
        img1.bmp
        img2.bmp
        ...
    input_modality_xxx/
        img1.bmp
        img2.bmp
        ...
    ...
    GT_xxx/
        img1.bmp
        img2.bmp
        ...
    GT_xxx/
        img1.bmp
        img2.bmp
        ...
    ...
```

# Quick Start
## Install dependencies
```bash
pip install -r requirements.txt
```
> Please be aware the dependencies include default torch libraries without the cuda driver, install the appropriate torch version to utilise cuda if needed.

## Must-have configurations for training
- `--dataroot` path to data
- `--train_ids` train id number
- `--data_size` input data size [H, W] separated with comma

If you wish to run the model with automatic datasplit scheme (`train_multihead_perstructure_weighted_lr_n_datasplit.py`), specify the trained_ids to the entirety of the dataset, and ignore the `--val_ids` option. 

If you wish to run other models without the automatic datasplit scheme, you would also need to specify `--val_ids`.

## Use your own data
If you wish to change the input or output channels (e.g. your data doesn't have the certain channels or you want to extend more channels), you would need to change the follow configurations.
- `--input_modalities` folder names of input image modalities, relative to dataroot
- `--binary_heads` each entry is a GT folder name used to build a binary mask for one head

## Run training
Run training with:
```bash
# replace _xxx with the model you wish to run
# e.g. train_multihead_perstructure_weighted_lr_n_datasplit.py
python ./train_xxx.py"
```