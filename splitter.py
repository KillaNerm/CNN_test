import pandas as pd
import os

from sklearn.model_selection import train_test_split


CIFAR10_CLASSES = {
    'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4,
    'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9
}


def split_data_cifar10(path, name_file: str, class_to_idx, valid_size=0.2, random_state=42, path_to_save=None):
    '''
    Function to split data into train/val sets, and save them
    '''


    if path_to_save is None:
        path_to_save = path


    train_data_name = f'train_seed_{random_state}_{1 - valid_size:.2f}.csv'
    validation_data_name = f'valid_seed_{random_state}_{valid_size:.2f}.csv' 
    
    labels_dataset = pd.read_csv(os.path.join(path, name_file)) # В змінну завантажуємо таблицю, за шляхом до, та імям файлу

    # Створюємо колонку 
    labels_dataset['label_index'] = labels_dataset['label'].map(class_to_idx) # Мітки класів переводимо в числа
    r"""Тут я б більше розібрався з мапінгом, як воно працює, тому що це дуже корисно.
        Він в приймає якусь функцію, і застосовує її до елементу, замість циклц фор,
        провіряє чи елемент є в списку, типу робить маску тру/фолс, а тоді видаляє все що фолс."""


    train_ids, validation_ids = train_test_split(
        labels_dataset['id'].values,
        test_size=valid_size,
        stratify=labels_dataset['label_index'].values, # Праметр має в валідаційних ДФ взяти все в рівних пропорціях
        random_state=random_state
    )

    # створюємо 2 датасети, тренувальний і валідаційний, попереднь видаливши з нього всі копії.
    train_dataset = labels_dataset[labels_dataset['id'].isin(train_ids)].reset_index(drop=True) 
    validation_dataset = labels_dataset[labels_dataset['id'].isin(validation_ids)].reset_index(drop=True)

    train_path = os.path.join(path_to_save, train_data_name)
    valid_path = os.path.join(path_to_save, validation_data_name)

    train_dataset.to_csv(train_path, index=False)
    validation_dataset.to_csv(valid_path, index=False)
    

path = 'CNN_lesson_cifar_10/cifar_10/' # Змінити під себе
path_save = 'CNN_lesson_cifar_10/cifar_10/data_labels_ready' # Змінити під себе
CIFAR10_CLASSES = {
    'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4,
    'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9
}

split_data_cifar10(path, 'trainLabels.csv', CIFAR10_CLASSES, path_to_save=path_save)


