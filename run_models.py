import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
torch.manual_seed(349)

import torchvision.transforms.v2 as tfs

from data_reader.reader import CIFAR10Dataset # Лоадер
from models.custom_models import CustomModel_V3 # Кастомна модель 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Використовуємо куда якщо є графічний процесор.
print("Я зараз працюю на:", device)


path_to_img = 'CNN_lesson_cifar_10/cifar_10/train'
path_to_csv_train = 'CNN_lesson_cifar_10/cifar_10/data_labels_ready/train_seed_42_0.80.csv'
path_to_csv_valid = 'CNN_lesson_cifar_10/cifar_10/data_labels_ready/valid_seed_42_0.20.csv'


transform = tfs.Compose([tfs.ToImage(), tfs.ToDtype(torch.float32, scale=True)]) # Трансформуємо зображення в тензор пайторч
loader_train = CIFAR10Dataset(path_to_img, path_to_csv_train, transform=transform) # Завантажуємо лоадер
train_data = data.DataLoader(loader_train, batch_size=256, shuffle=True)

loader_valid = CIFAR10Dataset(path_to_img, path_to_csv_valid, transform=transform) # Завантажуємо лоадер
valid_data = data.DataLoader(loader_valid, batch_size=256, shuffle=False)


# Ініціалізуємо модель
# model = CustomModel_V2(
#     input_channels=3,
#     out_filters=32,
#     kernel_size=3,
#     filters_layer_two=128,
#     filters_layer_three=64,
#     input_linear=1024,
#     out_linear=128
#     ).to(device)

model = CustomModel_V3(3).to(device)


load_state = torch.load('test_model_v3_4_50epoch.custom', weights_only=False)
model.load_state_dict(load_state)


class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

all_preds = []
all_labels = []

tqdm_valid_data = tqdm(valid_data, leave=True)

model.eval()
with torch.no_grad():
    for images, labels in valid_data:
        images = images.to(device)
        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)
        
        all_preds.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

# Детальний звіт
print(classification_report(all_labels, all_preds))

# Матриця плутанини
print(confusion_matrix(all_labels, all_preds))

accuracy = 100 * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
print(f'Accuracy: {accuracy:.2f}%')

# Матриця плутанини
cm = confusion_matrix(all_labels, all_preds)

# Візуалізація
plt.figure(figsize=(12, 10))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title(f'Confusion Matrix (Accuracy: {accuracy:.2f}%)', fontsize=16)
plt.colorbar()

tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45, ha='right')
plt.yticks(tick_marks, class_names)

# Додаємо числа в клітинки
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.show()