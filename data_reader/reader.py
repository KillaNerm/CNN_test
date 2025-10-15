import os
import pandas as pd

import torch
import torch.utils.data as data

from PIL import Image


class CIFAR10Dataset(data.Dataset):
    def __init__(self, path_to_img, path_to_csv, transform=None):
        """
        path_to_img = Шлях до папки з фото
        path_to_csv = до файлу CSV
        """
        
        self.path = os.path.join(path_to_img) # Шлях до папки з файлами
        self.transform = transform # Трансформація зображення
        self.data = pd.read_csv(path_to_csv) # Шлях до CSV файлу
        
        print(f'Dataset: {len(self.data)} images')

        
    def __getitem__(self, index):
        row = self.data.iloc[index]
        img_id = row['id']
        label = row['label_index']

        img_path = os.path.join(self.path, f'{img_id}.png') # Шлях до картинки
        
        """Ця конструкція буде краща, тому що вона закриває файл, буде більше вільної памяті."""
        with Image.open(img_path) as img:
            img = img.convert('RGB')
        # img = Image.open(img_path).convert('RGB') # Відкриавє зображення через PIL, та переводить в RGB 

        if self.transform: # If there is transform, he will use it
            img = self.transform(img)

        return img, torch.tensor(label, dtype=torch.long)


    def __len__(self):
        return len(self.data)
    




