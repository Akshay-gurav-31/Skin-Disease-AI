"""
Dataset Visualization Script for Skin Disease AI
Shows the distribution of different skin lesion types across train, validation, and test sets.
"""
import numpy as np
import tensorflow.keras as K
import pickle
import seaborn as sns
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, classification_report)
import matplotlib.pyplot as plt

# Load train, validation, and test sets
x_train = pickle.load(open('processed_data/x_train', 'rb'))
x_val = pickle.load(open('processed_data/x_val', 'rb'))
x_test = pickle.load(open('processed_data/x_test', 'rb'))
y_train = pickle.load(open('processed_data/y_train', 'rb'))
y_val = pickle.load(open('processed_data/y_val', 'rb'))
y_test = pickle.load(open('processed_data/y_test', 'rb'))

# Create pie chart showing dataset split distribution
data = [len(x_train), len(x_val), len(x_test)]
labels = ['train', 'val', 'test']

colors = sns.color_palette('pastel')[0:5]

plt.pie(data, labels=labels, colors=colors, autopct='%.0f%%')  # create pie chart
plt.title('Dataset Split Distribution')
plt.show()

# Analyze class distribution in each set
lbl_train, count_train = np.unique(y_train, return_counts=True)
lbl_val, count_val = np.unique(y_val, return_counts=True)
lbl_test, count_test = np.unique(y_test, return_counts=True)

temp = {0: 'acne', 1: 'carcinoma', 2: 'eczema', 3: 'keratosis', 4: 'millia', 5: 'rosacea'}
train_dict, val_dict, test_dict = {}, {}, {}
for i in range(len(lbl_train)):
    train_dict[temp[lbl_train[i]]] = count_train[i]
for i in range(len(lbl_val)):
    val_dict[temp[lbl_val[i]]] = count_val[i]
for i in range(len(lbl_test)):
    test_dict[temp[lbl_test[i]]] = count_test[i]

# Prepare data for bar plot
lst_lbl, lst_count, lst_type = [], [], []
for k, v in train_dict.items():
    lst_lbl.append(k)
    lst_type.append('train')
    lst_count.append(v)
for k, v in val_dict.items():
    lst_lbl.append(k)
    lst_type.append('validation')
    lst_count.append(v)
for k, v in test_dict.items():
    lst_lbl.append(k)
    lst_type.append('test')
    lst_count.append(v)

# Create bar plot showing class distribution across sets
sns.set_theme(style="whitegrid")
ax = sns.barplot(x=lst_type, y=lst_count, hue=lst_lbl)
for i in ax.containers:
    ax.bar_label(i,)
plt.title('Class Distribution Across Train/Validation/Test Sets')
plt.xlabel('Dataset Type')
plt.ylabel('Number of Images')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()