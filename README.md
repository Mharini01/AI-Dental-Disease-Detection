import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
import glob
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Dense, MaxPooling2D, Flatten, Convolution2D, Dropout, BatchNormalization
import warnings
warnings.filterwarnings("ignore")
dir_name_train_Calculus = 'dataset/TRAIN/Calculus'
dir_name_train_Data_caries = 'dataset/TRAIN/Data_caries'
dir_name_train_Gingivitis = 'dataset/TRAIN/Gingivitis'
dir_name_train_hypodontia = 'dataset/TRAIN/hypodontia'
dir_name_train_Tooth_Discoloration = 'dataset/TRAIN/Tooth_Discoloration'
def plot_images(item_dir, n=5):
    all_item_dir = os.listdir(item_dir)
    item_files = [os.path.join(item_dir, file) for file in all_item_dir][:n]
    
    plt.figure(figsize=(35, 10))
    for idx, img_path in enumerate(item_files):
        plt.subplot(2, n, idx+1)
        img = plt.imread(img_path)
        plt.imshow(img, cmap='gray')
        plt.axis('off')
    
    plt.tight_layout()
    def Images_details_Print_data(data, path):
    print(" ====== Images in: ", path)    
    for k, v in data.items():
        print("%s:\t%s" % (k, v))

def Images_details(path):
    files = [f for f in glob.glob(path + "**/*.*", recursive=True)]
    data = {}
    data['images_count'] = len(files)
    data['min_width'] = 10**100  # No image will be bigger than that
    data['max_width'] = 0
    data['min_height'] = 10**100  # No image will be bigger than that
    data['max_height'] = 0


    for f in files:
        im = Image.open(f)
        width, height = im.size
        data['min_width'] = min(width, data['min_width'])
        data['max_width'] = max(width, data['max_height'])
        data['min_height'] = min(height, data['min_height'])
        data['max_height'] = max(height, data['max_height'])

    Images_details_Print_data(data, path)
    print("")
print("Trainned data for  :")
print("")

Images_details(dir_name_train_Calculus)
print("")
plot_images(dir_name_train_Calculus)
