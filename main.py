
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
torch.manual_seed(349)

import torchvision.transforms.v2 as tfs


from data_reader.reader import CIFAR10Dataset # Лоадер
from models.custom_models import CustomModel_V2 # Кастомна модель 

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
model = CustomModel_V2(
    input_channels=3,
    out_filters=32,
    kernel_size=3,
    filters_layer_two=128,
    filters_layer_three=64,
    input_linear=1024,
    out_linear=128
    ).to(device)

model_v2 = CustomModel_V2(3) # Модель номер 2


optimizer = optim.Adam(params=model_v2.parameters(), lr=0.004, weight_decay=0.001)
loss_function = nn.CrossEntropyLoss()

epoch = 20
model_v2.train()

for _e in range(epoch):
    loss_mean = 0 # Середнє значення втрат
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
        loss_mean = 1 / lm_count*loss.item() + (1 - 1/lm_count) * loss_mean
        tqdm_train.set_description(f'Epoch [{_e + 1}/{epoch}], Loss_mean= {loss_mean:3f}')


Q_test = 0
count_test = 0
model_v2.eval()

test_tqdm = tqdm(valid_data, leave=True)
for x_test, y_test in test_tqdm:

    x_test = x_test.to(device)
    y_test = y_test.to(device)

    with torch.no_grad():
        p = model_v2(x_test)
        Q_test += loss_function(p, y_test).item()
        count_test += 1


Q_test /= count_test
print(Q_test)


# Зберігаємо власну модель 
st_my_model = model_v2.state_dict()
torch.save(st_my_model, f'test_model_v2_20epoch.custom')



