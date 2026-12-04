# %%
import os
from skimage.io import imread
from skimage.transform import resize
from PIL import Image
import numpy as np
# %%
categories=["cat500","Dog500"]
input_dir=
for category in categories:
    for file in os.listdir(os.path.join(input_dir,catoegory)):
        img_path=os.path.join(input_dir,category,file)
        print(img_path)
    