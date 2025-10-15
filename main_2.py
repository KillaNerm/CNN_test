
from tqdm import tqdm
import matplotlib.pyplot as plt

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

transform = tfs.Compose([tfs.ToImage(), 
                         tfs.ToDtype(torch.float32, scale=True),
                         tfs.RandomHorizontalFlip(p=0.5),
                         tfs.RandomCrop(32, padding=4),
                         tfs.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.2, 2.2)),
                         tfs.ColorJitter(brightness = 0.1, # Randomly adjust color jitter of the images
                                         contrast = 0.1, 
                                         saturation = 0.1)                         
                         ]) # Трансформуємо зображення в тензор пайторч

transform_valid = tfs.Compose([tfs.ToImage(), tfs.ToDtype(torch.float32, scale=True)])

loader_train = CIFAR10Dataset(path_to_img, path_to_csv_train, transform=transform) # Завантажуємо лоадер
train_data = data.DataLoader(loader_train, batch_size=256, shuffle=True)

loader_valid = CIFAR10Dataset(path_to_img, path_to_csv_valid, transform=transform_valid) # Завантажуємо лоадер
valid_data = data.DataLoader(loader_valid, batch_size=256, shuffle=False)

model_v2 = CustomModel_V3(3).to(device) # Модель номер 2


optimizer = optim.Adam(params=model_v2.parameters(), lr=0.001, weight_decay=1e-4)
loss_function = nn.CrossEntropyLoss()

epoch = 50
model_v2.train()

# Для збереження історії
train_losses = []
valid_losses = []
valid_accuracies = []

for _e in range(epoch):
    # === ТРЕНУВАННЯ ===
    model_v2.train()
    loss_mean = 0
    lm_count = 0

    tqdm_train = tqdm(train_data, leave=True)
    for x_train, y_train in tqdm_train:
        x_train = x_train.to(device)
        y_train = y_train.to(device)

        predict = model_v2(x_train)
        loss = loss_function(predict, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        lm_count += 1
        loss_mean = 1 / lm_count * loss.item() + (1 - 1/lm_count) * loss_mean
        tqdm_train.set_description(f'Epoch [{_e + 1}/{epoch}], Train Loss= {loss_mean:.4f}')
    
    train_losses.append(loss_mean)

    # === ВАЛІДАЦІЯ ===
    model_v2.eval()
    valid_loss = 0
    correct = 0
    total = 0

    test_tqdm = tqdm(valid_data, leave=True)
    with torch.no_grad():
        for x_test, y_test in test_tqdm:
            x_test = x_test.to(device)
            y_test = y_test.to(device)

            p = model_v2(x_test)
            valid_loss += loss_function(p, y_test).item()
            
            # Обчислюємо accuracy
            predictions = torch.argmax(p, dim=1)
            total += y_test.size(0)
            correct += (predictions == y_test).sum().item()
            
            test_tqdm.set_description(f'Epoch [{_e + 1}/{epoch}], Validation...')

    valid_loss /= len(valid_data)
    accuracy = 100 * correct / total
    
    valid_losses.append(valid_loss)
    valid_accuracies.append(accuracy)
    
    print(f'Epoch [{_e + 1}/{epoch}] - Train Loss: {loss_mean:.4f}, Valid Loss: {valid_loss:.4f}, Valid Accuracy: {accuracy:.2f}%')

# Зберігаємо модель
st_my_model = model_v2.state_dict()
torch.save(st_my_model, f'test_model_v3_4_50epoch.custom')

# === ВІЗУАЛІЗАЦІЯ МЕТРИК ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Графік Loss
ax1.plot(range(1, epoch + 1), train_losses, label='Train Loss', marker='o')
ax1.plot(range(1, epoch + 1), valid_losses, label='Valid Loss', marker='s')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training and Validation Loss')
ax1.legend()
ax1.grid(True)

# Графік Accuracy
ax2.plot(range(1, epoch + 1), valid_accuracies, label='Valid Accuracy', marker='o', color='green')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Validation Accuracy')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_metrics.png')
plt.show()

print(f'\nФінальна Valid Accuracy: {valid_accuracies[-1]:.2f}%')

