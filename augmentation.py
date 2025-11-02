"""
Data Augmentation Script for Skin Disease AI
Applies data augmentation techniques to balance underrepresented classes in the training dataset.
"""
import pickle
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from skimage.transform import rotate

# Load preprocessed training, validation, and test data
print("Loading preprocessed data...")
x_train = pickle.load(open('processed_data/x_train', 'rb'))
y_train = pickle.load(open('processed_data/y_train', 'rb'))
x_val = pickle.load(open('processed_data/x_val', 'rb'))
y_val = pickle.load(open('processed_data/y_val', 'rb'))
x_test = pickle.load(open('processed_data/x_test', 'rb'))
y_test = pickle.load(open('processed_data/y_test', 'rb'))

print(f"Original training samples: {len(x_train)}")

# Create a copy of the original training data for augmentation
original_x_train = x_train.copy()

# Initialize counters for class-specific augmentation
eczema_count = 0
keratosis_count = 0
rosacea_count = 0

# Apply data augmentation based on class labels
print("Applying data augmentation...")
for i in tqdm(range(len(original_x_train))):
    # Class 0: Acne - Augment every image
    if y_train[i] == 0:
        # Rotate image by 45 degrees
        rotated_img = rotate(original_x_train[i], angle=45, mode='wrap')
        x_train = np.append(x_train, [rotated_img], axis=0)
        y_train = np.append(y_train, 0)

    # Class 2: Eczema - Augment every 3rd image
    elif y_train[i] == 2:
        if eczema_count % 3 == 0:
            # Rotate image by 45 degrees
            rotated_img = rotate(original_x_train[i], angle=45, mode='wrap')
            x_train = np.append(x_train, [rotated_img], axis=0)
            
            # Flip image vertically
            flipped_img = np.flipud(original_x_train[i])
            x_train = np.append(x_train, [flipped_img], axis=0)
            
            # Add labels for augmented images
            for j in range(2):
                y_train = np.append(y_train, 2)
        eczema_count += 1

    # Class 3: Keratosis - Augment every 6th image
    elif y_train[i] == 3:
        if keratosis_count % 6 == 0:
            # Rotate image by 45 degrees
            rotated_img = rotate(original_x_train[i], angle=45, mode='wrap')
            x_train = np.append(x_train, [rotated_img], axis=0)
            
            # Flip image vertically
            flipped_img = np.flipud(original_x_train[i])
            x_train = np.append(x_train, [flipped_img], axis=0)
            
            # Add labels for augmented images
            for j in range(2):
                y_train = np.append(y_train, 3)
        keratosis_count += 1

    # Class 4: Millia - Augment every image with multiple transformations
    elif y_train[i] == 4:
        # Rotate image by 45 degrees
        rotated_img = rotate(original_x_train[i], angle=45, mode='wrap')
        x_train = np.append(x_train, [rotated_img], axis=0)
        
        # Flip image vertically
        flipped_ud = np.flipud(original_x_train[i])
        x_train = np.append(x_train, [flipped_ud], axis=0)
        
        # Flip image horizontally
        flipped_lr = np.fliplr(original_x_train[i])
        x_train = np.append(x_train, [flipped_lr], axis=0)
        
        # Flip horizontally then rotate by 270 degrees
        flipped_then_rotated = rotate(np.fliplr(original_x_train[i]), angle=270, mode='wrap')
        x_train = np.append(x_train, [flipped_then_rotated], axis=0)
        
        # Add labels for all augmented images
        for j in range(4):
            y_train = np.append(y_train, 4)

    # Class 5: Rosacea - Augment every 9th image
    elif y_train[i] == 5:
        if rosacea_count % 9 == 0:
            # Rotate image by 45 degrees
            rotated_img = rotate(original_x_train[i], angle=45, mode='wrap')
            x_train = np.append(x_train, [rotated_img], axis=0)
            
            # Flip image vertically
            flipped_img = np.flipud(original_x_train[i])
            x_train = np.append(x_train, [flipped_img], axis=0)
            
            # Add labels for augmented images
            for j in range(2):
                y_train = np.append(y_train, 5)
        rosacea_count += 1

# Shuffle the augmented training data
print("Shuffling augmented data...")
indices = np.random.permutation(len(x_train))
x_train = x_train[indices]
y_train = y_train[indices]

print(f"Augmented training samples: {len(x_train)}")

# Save augmented data
print("Saving augmented data...")

# Save augmented training data
with open("processed_data_after_aug/x_train", "wb") as f:
    pickle.dump(x_train, f)
    
with open("processed_data_after_aug/y_train", "wb") as f:
    pickle.dump(y_train, f)

# Save validation data (unchanged)
with open("processed_data_after_aug/x_val", "wb") as f:
    pickle.dump(x_val, f)
    
with open("processed_data_after_aug/y_val", "wb") as f:
    pickle.dump(y_val, f)

# Save test data (unchanged)
with open("processed_data_after_aug/x_test", "wb") as f:
    pickle.dump(x_test, f)
    
with open("processed_data_after_aug/y_test", "wb") as f:
    pickle.dump(y_test, f)

print("Data augmentation complete!")
print(f"Final training set size: {len(x_train)} samples")