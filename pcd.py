import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, BatchNormalization, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import categorical_crossentropy
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import load_img, img_to_array

print(f"TensorFlow Version: {tf.__version__}")

def preprocess_image(image_path, target_size=(256, 256)):

    img = load_img(image_path, target_size=target_size)
    img_array = img_to_array(img)
    
    # Konversi ke Grayscale
    gray_img = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gray_img)
    
    # Bilateral 
    bilateral_img = cv2.bilateralFilter(clahe_img, d=9, sigmaColor=75, sigmaSpace=75)
    
    # Gaussian 
    gaussian_img = cv2.GaussianBlur(bilateral_img, (5, 5), 0)

    processed_img = np.expand_dims(gaussian_img, axis=-1)
    processed_img = np.repeat(processed_img, 3, axis=-1) 

    processed_img = processed_img.astype('float32') / 255.0
    
    return processed_img

# Model U-Net
def unet_model(input_size=(256, 256, 3), num_classes=3):
    inputs = Input(input_size)
    
    def conv_block(x, filters):
        conv = Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(x)
        conv = BatchNormalization()(conv)
        conv = Activation('relu')(conv)
        conv = Conv2D(filters, 3, padding='same', kernel_initializer='he_normal')(conv)
        conv = BatchNormalization()(conv)
        conv = Activation('relu')(conv)
        return conv

    # Encoder
    conv1 = conv_block(inputs, 64)
    pool1 = MaxPooling2D(pool_size=(2, 2))(conv1)

    conv2 = conv_block(pool1, 128)
    pool2 = MaxPooling2D(pool_size=(2, 2))(conv2)
    
    conv3 = conv_block(pool2, 256)
    pool3 = MaxPooling2D(pool_size=(2, 2))(conv3)

    # Bottleneck
    conv_base = conv_block(pool3, 512)
    
    # Decoder
    up4 = Conv2D(256, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(conv_base))
    merge4 = concatenate([conv3, up4], axis=3)
    conv4 = conv_block(merge4, 256)

    up5 = Conv2D(128, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(conv4))
    merge5 = concatenate([conv2, up5], axis=3)
    conv5 = conv_block(merge5, 128)
    
    up6 = Conv2D(64, 2, activation='relu', padding='same', kernel_initializer='he_normal')(UpSampling2D(size=(2, 2))(conv5))
    merge6 = concatenate([conv1, up6], axis=3)
    conv6 = conv_block(merge6, 64)    
    output = Conv2D(num_classes, 1, activation='softmax')(conv6)
    
    model = Model(inputs=inputs, outputs=output)
    
    return model

TARGET_SIZE = (256, 256)
NUM_CLASSES = 3 

IMAGE_DIR = "Input" 
MASK_DIR = "GT" 


def load_data(image_dir, mask_dir, target_size, num_classes):
    images = []
    masks = []
    
    try:
        file_names = sorted(os.listdir(image_dir))
    except FileNotFoundError:
        return None, None
    
    for file_name in file_names:
        if file_name.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.BMP')):
            image_path = os.path.join(image_dir, file_name)
            
            mask_path = os.path.join(mask_dir, file_name) 

            if not os.path.exists(mask_path):
                 base_name, _ = os.path.splitext(file_name)
                 mask_path_alt = os.path.join(mask_dir, base_name + '.png')
                 if os.path.exists(mask_path_alt):
                     mask_path = mask_path_alt
                 else:
                     continue
            
            try:
                preprocessed_img = preprocess_image(image_path, target_size)
                images.append(preprocessed_img)
            except Exception as e:
                continue
            
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue

            mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

            mask = mask.astype(np.uint8)
            max_val = np.max(mask)
            if max_val > (num_classes - 1):
                 remapped_mask = np.zeros(mask.shape, dtype=np.uint8)
                 remapped_mask[mask == 207] = 2 
                 remapped_mask[mask == 100] = 1 
                 mask = remapped_mask

            mask_one_hot = to_categorical(mask, num_classes=num_classes)
            masks.append(mask_one_hot)

    if not images:
        return None, None

    return np.array(images), np.array(masks)

def train_unet():
    X, Y = load_data(IMAGE_DIR, MASK_DIR, TARGET_SIZE, NUM_CLASSES)
    
    if X is None:
        return

    print(f"\nTotal Citra Dimuat: {X.shape[0]}")
    print(f"Bentuk Citra Input (Pre-processed): {X.shape}")
    print(f"Bentuk Masker Output (One-Hot): {Y.shape}")
    
    # 2. Bagi Data menjadi Training dan Validation
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.15, random_state=42)
    
    print(f"Data Training: {X_train.shape[0]} samples")
    print(f"Data Validation: {X_val.shape[0]} samples")

    # Inisialisasi dan Kompilasi Model
    model = unet_model(input_size=X_train.shape[1:], num_classes=Y_train.shape[-1])
    
    model.compile(optimizer=Adam(learning_rate=1e-4), 
                  loss=categorical_crossentropy, 
                  metrics=['accuracy'])
    
    # Pelatihan Model
    print("\Memulai Pelatihan U-Net")
    history = model.fit(X_train, Y_train, 
                        batch_size=8, 
                        epochs=50, 
                        validation_data=(X_val, Y_val),
                        shuffle=True)
    
    model_save_path = "unet_segmentation_cervical_cells.h5"
    model.save(model_save_path)
    print(f"Pelatihan selesai. Model disimpan di: {model_save_path}")

train_unet()

