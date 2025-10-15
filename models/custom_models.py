import torch
import torch.nn as nn


class CustomModel_V2(nn.Module):
    '''
    Проста модель на 3 згортки
    Модель виключно для тесту
    '''
    def __init__(self, input_channels, out_filters, 
                 filters_layer_two, filters_layer_three,
                 input_linear, out_linear, 
                 kernel_size, padding='same' ):
        '''
        input_channels - Number of input channels
        out_filters - 
        ketnel_size - Core size
        padding - 
        '''
        super().__init__()

        # Згорткові шари.
        self.layer1 = nn.Conv2d(input_channels, out_filters, kernel_size, padding=padding)
        self.batch_norml1 = nn.BatchNorm2d(out_filters)

        self.layer2 = nn.Conv2d(out_filters, filters_layer_two, kernel_size, padding=padding)
        self.batch_norml2 = nn.BatchNorm2d(filters_layer_two)
        
        self.layer3 = nn.Conv2d(filters_layer_two, filters_layer_three, kernel_size, padding=padding)
        self.batch_norml3 = nn.BatchNorm2d(filters_layer_three)
        
        self.maxpool = nn.MaxPool2d(2)

        self.linear1 = nn.Linear(input_linear, out_linear)
        self.linear2 = nn.Linear(out_linear, 10)


    def forward(self, x):
        # Перший шар, на вхід 32х32
        x = self.layer1(x)
        x = self.batch_norml1(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 16х16

        # Другий шар, вхід 16х16
        x = self.layer2(x)
        x = self.batch_norml2(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 8х8
        
        # Третій шар, Вхід 8х8
        x = self.layer3(x)
        x = self.batch_norml3(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 4х4 

        # Четвертий шар. Вирівнюємо вектор, пропускаємо крізь лінійну мережу.
        x = torch.flatten(x, start_dim=1)
        x = self.linear1(x)
        x = nn.functional.relu(x)
        x = self.linear2(x)

        return x



class CustomModel_V2(nn.Module):
    '''
    Модель з дублюванням Conv шарів, ідейка з VGG
    '''
    def __init__(self, input_channels = 3, padding='same' ):
        out_filters = 64
        filters_layer_two = 256  
        filters_layer_three = 64
        input_linear = 1024
        out_linear = 128
        kernel_size = 3
        
        super().__init__()

        # Згорткові шари.
        self.layer1_1 = nn.Conv2d(input_channels, out_filters, kernel_size, padding=padding)
        self.layer1_2 = nn.Conv2d(out_filters, out_filters, kernel_size, padding=padding)
        self.batch_norml1 = nn.BatchNorm2d(out_filters)

        self.layer2_1 = nn.Conv2d(out_filters, filters_layer_two, kernel_size, padding=padding)
        self.layer2_2 = nn.Conv2d(filters_layer_two, filters_layer_two, kernel_size, padding=padding)
        self.batch_norml2 = nn.BatchNorm2d(filters_layer_two)
        
        self.layer3_1 = nn.Conv2d(filters_layer_two, filters_layer_three, kernel_size, padding=padding)
        self.layer3_2 = nn.Conv2d(filters_layer_three, filters_layer_three, kernel_size, padding=padding)
        self.layer3_3 = nn.Conv2d(filters_layer_three, filters_layer_three, kernel_size, padding=padding)
        self.batch_norml3 = nn.BatchNorm2d(filters_layer_three)
        
        self.maxpool = nn.MaxPool2d(2)

        self.linear1 = nn.Linear(input_linear, out_linear)
        self.linear2 = nn.Linear(out_linear, 10)


    def forward(self, x):
        # Перший шар, на вхід 32х32
        x = self.layer1_1(x)
        x = nn.functional.relu(x)
        x = self.layer1_2(x)
        x = self.batch_norml1(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 16х16

        # Другий шар, вхід 16х16
        x = self.layer2_1(x)
        x = nn.functional.relu(x)
        x = self.layer2_2(x)
        x = self.batch_norml2(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 8х8
        
        # Третій шар, Вхід 8х8
        x = self.layer3_1(x)
        x = nn.functional.relu(x)
        x = self.layer3_2(x)
        x = nn.functional.relu(x)
        x = self.layer3_3(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 4х4 

        # Четвертий шар. Вирівнюємо вектор, пропускаємо крізь лінійну мережу.
        x = torch.flatten(x, start_dim=1)
        x = self.linear1(x)
        x = nn.functional.relu(x)
        x = self.linear2(x)

        return x





class CustomModel_V3(nn.Module):
    '''
    Модель з дублюванням Conv шарів, без нормалізації, ідейка з VGG
    '''
    def __init__(self, input_channels = 3, padding='same' ):
        out_filters = 64
        filters_layer_two = 256  
        filters_layer_three = 64
        input_linear = 1024
        out_linear = 128
        kernel_size = 3
        
        super().__init__()

        # Згорткові шари.
        self.layer1_1 = nn.Conv2d(input_channels, out_filters, kernel_size, padding=padding)
        self.layer1_2 = nn.Conv2d(out_filters, out_filters, kernel_size, padding=padding)
        self.batch_norml1_1 = nn.BatchNorm2d(out_filters)
        self.batch_norml1_2 = nn.BatchNorm2d(out_filters)

        self.layer2_1 = nn.Conv2d(out_filters, filters_layer_two, kernel_size, padding=padding)
        self.layer2_2 = nn.Conv2d(filters_layer_two, filters_layer_two, kernel_size, padding=padding)
        self.batch_norml2_1 = nn.BatchNorm2d(filters_layer_two)
        self.batch_norml2_2 = nn.BatchNorm2d(filters_layer_two)
        
        self.layer3_1 = nn.Conv2d(filters_layer_two, filters_layer_three, kernel_size, padding=padding)
        self.layer3_2 = nn.Conv2d(filters_layer_three, filters_layer_three, kernel_size, padding=padding)
        self.layer3_3 = nn.Conv2d(filters_layer_three, filters_layer_three, kernel_size, padding=padding)
        self.batch_norml3_1 = nn.BatchNorm2d(filters_layer_three)
        self.batch_norml3_2 = nn.BatchNorm2d(filters_layer_three)
        self.batch_norml3_3 = nn.BatchNorm2d(filters_layer_three)
        
        self.maxpool = nn.MaxPool2d(2)

        self.linear1 = nn.Linear(input_linear, out_linear)
        self.linear2 = nn.Linear(out_linear, 10)


    def forward(self, x):
        # Перший шар, на вхід 32х32
        x = self.layer1_1(x)
        x = self.batch_norml1_1(x)
        x = nn.functional.relu(x)
        x = self.layer1_2(x)
        x = self.batch_norml1_2(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 16х16

        # Другий шар, вхід 16х16
        x = self.layer2_1(x)
        x = self.batch_norml2_1(x)
        x = nn.functional.relu(x)
        x = self.layer2_2(x)
        x = self.batch_norml2_2(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 8х8
        
        # Третій шар, Вхід 8х8
        x = self.layer3_1(x)
        x = self.batch_norml3_1(x)
        x = nn.functional.relu(x)
        x = self.layer3_2(x)
        x = self.batch_norml3_2(x)
        x = nn.functional.relu(x)
        x = self.layer3_3(x)
        x = self.batch_norml3_3(x)
        x = nn.functional.relu(x)
        x = self.maxpool(x) # Вихід 4х4 

        # Четвертий шар. Вирівнюємо вектор, пропускаємо крізь лінійну мережу.
        x = torch.flatten(x, start_dim=1)
        x = self.linear1(x)
        x = nn.functional.relu(x)
        x = self.linear2(x)

        return x