import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


class Model(nn.Module):
    def __init__(self, in_features=4, h1=8, h2=9, out_features=3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x

torch.manual_seed(32)
model = Model()


plt.plot([1, 2, 3])
plt.savefig("test_plot.png")
plt.close()


url = 'iris.csv'
my_df = pd.read_csv(
    url,
    header=None,
    names=['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'variety']
)

print('CSV exists:', os.path.exists(url))
print('shape:', my_df.shape)
print(my_df.head())


my_df['variety'] = my_df['variety'].replace({
    'Iris-setosa': 0,
    'Iris-versicolor': 1,
    'Iris-virginica': 2
})
print(my_df.head())

X = my_df.drop('variety', axis=1).values
y = my_df['variety'].values


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=32
)

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)


criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 100
losses = []

for i in range(epochs):
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss.item())

    if i % 10 == 0:
        print(f'Epoch {i} Loss: {loss.item():.4f}')

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

plt.plot(range(epochs), losses)
plt.ylabel('Loss/error')
plt.xlabel('Epoch')
plt.show()

with torch.no_grad():
    y_eval = model.forward(X_test)
    loss = criterion(y_eval, y_test)   

loss

correct = 0
with torch.no_grad():
    for i, data in enumerate(X_test):
        y_val = model(data.unsqueeze(0))

        if y_test[i].item() == 0:
            X = 'Iris-setosa'  
        elif y_test[i].item() == 1:
            X = 'Iris-versicolor'
        else:
            X = 'Iris-virginica'

        print(f'{i+1}.) {str(y_val)} \t {y_test[i]}\t {y_val.argmax().item()} \t')

        if y_val.argmax().item() == y_test[i].item():
            correct += 1 

print(f'We got {correct} correct!')


new_iris = torch.tensor([4.7, 3.2, 1.3, 0.2])

with torch.no_grad():
    print(model(new_iris))

torch.save(model.state_dict(), "model.pt")
print("Model saved as model.pt!")