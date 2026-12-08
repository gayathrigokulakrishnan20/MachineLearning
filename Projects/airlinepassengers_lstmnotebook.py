# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
# %%
#Load the dataset
df = pd.read_excel(Path(__file__).resolve().parent / 'data' / 'airline-passengers.xls')
df.head()
# %%
plt.plot(df.iloc[:,1].values)
plt.xlabel("time")
plt.ylabel("Number of Passenger")
plt.title("International Airline Passenger")
plt.show()
# %%
df = df['Passengers'].values.reshape(-1,1)
# %%
scaler = MinMaxScaler(feature_range = (0,1))
df = scaler.fit_transform(df)
# %%
train_data = df[:int(len(df)*0.8)]
test_data = df[int(len(df)*0.8):]
# %%
def create_dataset (df, window_size):
    X, y = [], []
    for i in range(len(df) - window_size -1):
        X.append(df[i:(i + window_size), 0])
        y.append(df[i + window_size, 0])
    return np.array(X), np.array(y)
window_size = 1
# %%
X_train, y_train = create_dataset(train_data, window_size)
X_test, y_test = create_dataset(test_data, window_size)
# %%
X_train = np.reshape(X_train, (X_train.shape[0], 1, X_train.shape[1]))
X_test = np.reshape(X_test, (X_test.shape[0], 1, X_test.shape[1]))
# %%
model = Sequential()

model.add(LSTM(units = 30,activation='relu',return_sequences = True, input_shape = (X_train.shape[1], 1)))
model.add(Dropout(rate = 0.2))

model.add(LSTM(units = 40,activation='relu', return_sequences = True))
model.add(Dropout(rate = 0.3))

model.add(LSTM(units = 50,activation='relu', return_sequences = True))
model.add(Dropout(rate = 0.4))

model.add(LSTM(units = 70, return_sequences = False))
model.add(Dropout(rate = 0.5))

model.add(Dense(units = 1))

model.summary()

model.compile(optimizer='adam', 
              loss='mean_squared_error')
# %%
history = model.fit(X_train, y_train,
                    epochs=100,
                    batch_size=32)
# %%
plt.plot(history.history['loss'], label='Training loss')
plt.title('Training loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()
# %%
trainPredict = model.predict(X_train)
testPredict = model.predict(X_test)
# %%
plt.plot(scaler.inverse_transform(y_test.reshape(-1,1)), color='blue', label='Air Passenger')
plt.plot(scaler.inverse_transform(testPredict.reshape(-1,1)), color='red', label='Predicted Air Passenger')
plt.title('Air Passenger Prediction')
plt.xlabel('Time')
plt.ylabel('# Passenger')
plt.legend()
plt.show()
# %%
model.compile(optimizer='sgd', 
              loss='mean_squared_error')
# %%
second = model.fit(X_train, y_train,
                    epochs=50,
                    batch_size=32)
