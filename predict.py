"""
Batch Prediction Script for Skin Disease AI
Loads the trained model and predicts skin conditions for a batch of images from a directory.
"""
import os
import numpy as np
from tqdm import tqdm
import tensorflow.keras as K
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import img_to_array

# Load the trained model
print("Loading trained model...")
model = K.models.load_model("final_trained_model")

# Class names for skin conditions
CLASS_NAMES = ['acne', 'carcinoma', 'eczema', 'keratosis', 'millia', 'rosacea']

# Load images from directory for prediction
img_path = os.listdir('images_to_predict_dir')

print(f"Found {len(img_path)} images for prediction...")

# Process each image and generate predictions
for i in tqdm(img_path):
    try:
        # Construct full file path
        file_path = os.path.join('images_to_predict_dir', i)
        
        # Load and preprocess image (299x299 for Xception model)
        img = image.load_img(file_path, target_size=(299, 299))
        img_array = img_to_array(img)
        processed_img = K.applications.xception.preprocess_input(img_array)
        
        # Make prediction
        prediction = model.predict(np.array([processed_img]))[0]
        predicted_class = np.argmax(prediction)
        
        # Format results
        results = [(CLASS_NAMES[i], float(prediction[i]) * 100.0) for i in range(len(prediction))]
        results.sort(reverse=True, key=lambda x: x[1])
        
        # Display results
        print(f'\nImage name: {i}')
        for j in range(min(6, len(results))):  # Show up to 6 results
            (class_name, prob) = results[j]
            print(f"Top {j + 1}: {class_name} - {prob:.2f}%")
            
    except Exception as e:
        print(f"Error processing {i}: {str(e)}")

print("\nBatch prediction complete!")