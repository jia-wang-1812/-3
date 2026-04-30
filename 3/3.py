# ===================== 1. 导入库 =====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ===================== 2. 读取数据 =====================
# 训练数据
df_train = pd.read_csv("LSTM-Multivariate_pollution.csv")
# 测试数据
df_test = pd.read_csv("pollution_test_data1.csv")

# 查看训练数据
print("训练集形状:", df_train.shape)
print(df_train.head())

# ===================== 3. 特征选择与处理 =====================
# 使用的特征（和数据集一致）
features = ['dew', 'temp', 'press', 'wnd_spd', 'snow', 'rain', 'pollution']
df_train = df_train[features]
df_test = df_test[features]

# 合并用于统一归一化（更标准）
all_data = pd.concat([df_train, df_test], axis=0).values

# 归一化到 [0,1]
scaler = MinMaxScaler(feature_range=(0, 1))
all_data_scaled = scaler.fit_transform(all_data)

# 拆分回训练/测试
train_scaled = all_data_scaled[:len(df_train)]
test_scaled = all_data_scaled[len(df_train):]

# ===================== 4. 构造序列样本 =====================
def create_sequences(data, time_steps=24):
    X, y = [], []
    for i in range(time_steps, len(data)):
        X.append(data[i-time_steps : i, :])   # 前 time_steps 小时所有特征
        y.append(data[i, -1])                # 预测当前小时的 pollution
    return np.array(X), np.array(y)

time_steps = 24  # 用过去24小时预测下1小时
X_train, y_train = create_sequences(train_scaled, time_steps)
X_test, y_test = create_sequences(test_scaled, time_steps)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# ===================== 5. 搭建 LSTM 模型 =====================
model = Sequential()
model.add(LSTM(units=50, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))
model.add(LSTM(units=50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(units=25))
model.add(Dense(units=1))  # 输出：下一小时污染值

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# ===================== 6. 训练 =====================
history = model.fit(
    X_train, y_train,
    batch_size=32,
    epochs=20,
    validation_data=(X_test, y_test)
)

# ===================== 7. 预测 =====================
predictions = model.predict(X_test)

# 把预测结果反归一化（只反归一化 pollution 列）
# 构造 dummy 特征矩阵
dummy = np.zeros(shape=(len(predictions), 7))
dummy[:, -1] = predictions.reshape(-1)
predictions = scaler.inverse_transform(dummy)[:, -1]

dummy_y = np.zeros(shape=(len(y_test), 7))
dummy_y[:, -1] = y_test.reshape(-1)
y_test_actual = scaler.inverse_transform(dummy_y)[:, -1]

# ===================== 8. 评估与绘图 =====================
plt.figure(figsize=(12,6))
plt.plot(y_test_actual, label='Actual Pollution')
plt.plot(predictions, label='Predicted Pollution')
plt.title('PM2.5 Prediction (LSTM)')
plt.xlabel('Time Step')
plt.ylabel('Pollution')
plt.legend()
plt.show()

# 计算 RMSE
rmse = np.sqrt(np.mean((predictions - y_test_actual)**2))
print('Test RMSE:', rmse)

# 绘制训练损失与验证损失曲线
plt.figure(figsize=(10,6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.show()