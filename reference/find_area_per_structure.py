import os
import numpy as np
from PIL import Image
from pathlib import Path

CASE_MASK_DIR = r"F:\OCTA PUBLIC DATASET\OCTA 500\Label_all_3and6"

structure_arr = ["GT_Artery", "GT_Capillary", "GT_FAZ", "GT_LargeVessel", "GT_Vein"]

structure_areas = {
    "GT_Artery": 0,
    "GT_Capillary": 0,
    "GT_FAZ": 0,
    "GT_LargeVessel": 0,
    "GT_Vein": 0
}

for structure in structure_arr:
   # Read all bmp files under ${CASE_MASK_DIR}\{structure}
   structure_dir = Path(CASE_MASK_DIR) / structure
   mask_files = list(structure_dir.glob("*.bmp"))
   for mask_file in mask_files:
       mask = np.array(Image.open(mask_file).convert("L")) / 255 # Either 0 or 1
       area = np.sum(mask)
       print(f"{mask_file}: {area}")
       structure_areas[structure] += area

for structure, total_area in structure_areas.items():
    print(f"Total area for {structure}: {total_area}")
    print(f"Average area for {structure}: {total_area / len(list((Path(CASE_MASK_DIR) / structure).glob('*.bmp')))}")
    