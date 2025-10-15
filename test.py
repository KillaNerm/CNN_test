import os
import numpy as np
import pandas as pd







path = 'CNN_lesson_cifar_10/cifar_10/'
path = os.path.join(path, 'train')


labels_dataframe = pd.read_csv(os.path.join("CNN_lesson_cifar_10/cifar_10/", 'trainLabels.csv'))

print(labels_dataframe.head())