import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import Perceptron
from matplotlib.colors import ListedColormap

df = pd.read_csv('https://archive.ics.uci.edu/ml/''machine-learning-databases/iris/iris.data', header=None, encoding='utf-8')

#select setosa and versicolor and represent them as binary integers
y = df.iloc[0:100, 4].values
y = np.where(y == 'Iris-setosa', 0, 1)

#extra sepal length and petal length
X = df.iloc[0:100, [0,2]].values

#plot data
plt.scatter(X[:50, 0], X[:50, 1],
                color ='red', marker = 'o', label = 'Setosa')

plt.scatter(X[50:100, 0], X[50:100, 1],
                color='blue', marker='s', label='Versicolor')

plt.xlabel('Sepal Length [cm]')
plt.ylabel('Petal Legnth [cm]')
plt.legend(loc='upper left')
plt.show()

ppn = Perceptron.Perceptron(eta=0.1, n_iter=10)
ppn.fit(X, y)
plt.plot(range(1, len(ppn.errors) + 1), ppn.errors, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of updates')
plt.show()