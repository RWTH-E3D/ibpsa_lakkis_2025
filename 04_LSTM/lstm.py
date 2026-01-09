import numpy as np
import pandas as pd
import scipy.io as sio
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
import keras
import random
import matplotlib.pyplot as plt

# Set font properties to match Thesis
plt.rc('font', family='Times New Roman', size=20)

# Define shape parameters class
class ShapeParameters:
    n_steps_in = 24 
    n_steps_out = 24
    n_features = 1

# Define hyperparameters class
class Hyperparameters:
    nr_epochs = 100
    batch_size = 256

# Define tuning parameters class
class TuningParam:
    nr_rnn = [3]
    nr_ff = [1]
    lr = [0.01]
    hidden_rnn = [50]
    hidden_ff = [100]
    dropout_rate = [0]

# Function to create sequences for training and validation
def create_sequences(data, n_steps_in, n_steps_out):
    x_all, y_all = [], []
    for i in range(len(data) - n_steps_in - n_steps_out + 1):
        x_all.append(data[i:i + n_steps_in])
        y_all.append(data[i + n_steps_in:i + n_steps_in + n_steps_out])
    return np.array(x_all), np.array(y_all)

# Function to build the model
def build_model(nr_rnn, nr_ff, lr_, hidden_rnn, hidden_ff, dropout_rate, n_features, n_steps_in, n_steps_out):
    model = Sequential()
    dropout_ = keras.layers.Dropout(dropout_rate, noise_shape=None, seed=None)
    if nr_rnn > 1:
        for _ in range(nr_rnn):
            model.add(LSTM(hidden_rnn, activation='tanh', return_sequences=True, input_shape=(n_steps_in, n_features)))
            model.add(dropout_)
    model.add(LSTM(hidden_rnn, activation='tanh', return_sequences=False, input_shape=(n_steps_in, n_features)))
    for _ in range(nr_ff + 1):
        model.add(Dense(hidden_ff, activation='relu'))
        model.add(dropout_)
    model.add(Dense(n_steps_out))
    defined_optimizer = keras.optimizers.Adam(learning_rate=lr_, decay=0.0, clipnorm=0.1)
    model.compile(loss='mean_squared_error', optimizer=defined_optimizer, metrics=['accuracy'])
    return model

# Function to calculate RMSE
def calculate_errors(y_true, y_pred):
    if y_true.shape[-1] == 1:
        y_true = y_true.reshape(y_true.shape[0], y_true.shape[1])
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return rmse

# Function to train and test the model
def run_train_and_test(nr_days, X, y, eval_data, nr_rnn, nr_ff, lr, hidden_rnn, hidden_ff, dropout_rate):
    path_ending = f'rnn_{nr_rnn}ff_{nr_ff}lr_{lr}rnn_{hidden_rnn}ff_{hidden_ff}'
    sess_par = Hyperparameters()
    shape_params = ShapeParameters()
    n_steps_in = shape_params.n_steps_in * nr_days
    n_steps_out = shape_params.n_steps_out
    n_features = shape_params.n_features
    model = build_model(nr_rnn, nr_ff, lr, hidden_rnn, hidden_ff, dropout_rate, n_features, n_steps_in, n_steps_out)
    model.fit(X, y, epochs=sess_par.nr_epochs, verbose=1, batch_size=sess_par.batch_size)
    results = {}
    for name, (X_valid, y_valid) in eval_data.items():
        X_valid = X_valid.reshape(-1, n_steps_in, n_features)
        y_valid = y_valid.reshape(-1, n_steps_out, n_features)
        y_pred_all = model.predict(X_valid, verbose=0)
        y_pred_all = y_pred_all.reshape(-1, n_steps_out)
        rmse = calculate_errors(y_valid, y_pred_all)
        results[name] = rmse
        np.savetxt('pred_' + path_ending + f'_{name}.txt', y_pred_all, fmt="%f")
        np.savetxt('real_' + path_ending + f'_{name}.txt', y_valid.reshape(-1, n_steps_out), fmt="%f")
    return results

# Main code 
nr_rnn = 3
nr_ff = 1
nr_days = 1

#Fix seed
seed_value = 42
random.seed(seed_value)

# Load datasets
Fox_office_Israel = pd.read_csv('Fox_office_Israel.csv', index_col=0, parse_dates=True)
Fox_office_Alice = pd.read_csv('Fox_office_Alice.csv', index_col=0, parse_dates=True)
Fox_office_Yong = pd.read_csv('Fox_office_Yong.csv', index_col=0, parse_dates=True)
Fox_office_Vicki = pd.read_csv('Fox_office_Vicki.csv', index_col=0, parse_dates=True)
Hog_office_Candi = pd.read_csv('Hog_office_Candi.csv', index_col=0, parse_dates=True)
Hog_office_Josefina = pd.read_csv('Hog_office_Josefina.csv', index_col=0, parse_dates=True)
Hog_office_Almeda = pd.read_csv('Hog_office_Almeda.csv', index_col=0, parse_dates=True)
Hog_office_Elke = pd.read_csv('Hog_office_Elke.csv', index_col=0, parse_dates=True)

# Split datasets into training and validation sets
#Dataset 1
split_point = int(len(Fox_office_Israel) * 0.7 + 12)
train_Fox_office_Israel = Fox_office_Israel.iloc[:split_point]
validation_Fox_office_Israel = Fox_office_Israel.iloc[split_point:]
validation_Fox_office_Alice = Fox_office_Alice.iloc[split_point:]
validation_Fox_office_Yong = Fox_office_Yong.iloc[split_point:]
validation_Fox_office_Vicki = Fox_office_Vicki.iloc[split_point:]

#Dataset 2
split_point = int(len(Hog_office_Candi) * 0.7 + 12)
train_Hog_office_Candi = Hog_office_Candi.iloc[:split_point]
validation_Hog_office_Candi = Hog_office_Candi.iloc[split_point:]
validation_Hog_office_Josefina = Hog_office_Josefina.iloc[split_point:]
validation_Hog_office_Elke = Hog_office_Elke.iloc[split_point:]
validation_Hog_office_Almeda = Hog_office_Almeda.iloc[split_point:]

# Convert DataFrames to numpy arrays and create sequences
train_Fox_office_Israel_array = train_Fox_office_Israel.values.reshape(-1, 1)
validation_Fox_office_Israel_array = validation_Fox_office_Israel.values.reshape(-1, 1)
validation_Fox_office_Alice_array = validation_Fox_office_Alice.values.reshape(-1, 1)
validation_Fox_office_Yong_array = validation_Fox_office_Yong.values.reshape(-1, 1)
validation_Fox_office_Vicki_array = validation_Fox_office_Vicki.values.reshape(-1, 1)

train_Hog_office_Candi_array = train_Hog_office_Candi.values.reshape(-1, 1)
validation_Hog_office_Candi_array = validation_Hog_office_Candi.values.reshape(-1, 1)
validation_Hog_office_Josefina_array = validation_Hog_office_Josefina.values.reshape(-1, 1)
validation_Hog_office_Elke_array = validation_Hog_office_Elke.values.reshape(-1, 1)
validation_Hog_office_Almeda_array = validation_Hog_office_Almeda.values.reshape(-1, 1)

# Define shape parameters
shape_params = ShapeParameters()

# Create training and validation sequences
x_train_Israel, y_train_Israel = create_sequences(train_Fox_office_Israel_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Israel, y_valid_Israel = create_sequences(validation_Fox_office_Israel_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Alice, y_valid_Alice = create_sequences(validation_Fox_office_Alice_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Yong, y_valid_Yong = create_sequences(validation_Fox_office_Yong_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Vicki, y_valid_Vicki = create_sequences(validation_Fox_office_Vicki_array, shape_params.n_steps_in, shape_params.n_steps_out)

x_train_Candi, y_train_Candi = create_sequences(train_Hog_office_Candi_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Candi, y_valid_Candi = create_sequences(validation_Hog_office_Candi_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Josefina, y_valid_Josefina = create_sequences(validation_Hog_office_Josefina_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Elke, y_valid_Elke = create_sequences(validation_Hog_office_Elke_array, shape_params.n_steps_in, shape_params.n_steps_out)
x_valid_Almeda, y_valid_Almeda = create_sequences(validation_Hog_office_Almeda_array, shape_params.n_steps_in, shape_params.n_steps_out)

# Create training and evaluation dictionaries
data_targets_train_1 = {
    "x_all": x_train_Israel,
    "y_all": y_train_Israel
}

data_targets_eval_1 = {
    "Israel": (x_valid_Israel, y_valid_Israel),
    "Vicki": (x_valid_Vicki, y_valid_Vicki),
    "Yong": (x_valid_Yong, y_valid_Yong),
    "Alice": (x_valid_Alice, y_valid_Alice),
    
}

data_targets_train_2 = {
    "x_all": x_train_Candi,
    "y_all": y_train_Candi
}

data_targets_eval_2 = {
    "Candi": (x_valid_Candi, y_valid_Candi),
    "Josefina": (x_valid_Josefina, y_valid_Josefina),
    "Elke": (x_valid_Elke, y_valid_Elke),
    "Almeda": (x_valid_Almeda, y_valid_Almeda)
}

# Save data to .mat files
sio.savemat('fox_office_data.mat', data_targets_eval_1)
sio.savemat('hog_office_data.mat', data_targets_eval_2)

# Hyperparameter tuning loops
tuning = TuningParam()
for lr in tuning.lr:
    for hidden_rnn in tuning.hidden_rnn:
        for hidden_ff in tuning.hidden_ff:
            for dp in tuning.dropout_rate:
                results_1 = run_train_and_test(nr_days, data_targets_train_1["x_all"], data_targets_train_1["y_all"], data_targets_eval_1, nr_rnn, nr_ff, lr, hidden_rnn, hidden_ff, dp)
                results_2 = run_train_and_test(nr_days, data_targets_train_2["x_all"], data_targets_train_2["y_all"], data_targets_eval_2, nr_rnn, nr_ff, lr, hidden_rnn, hidden_ff, dp)
                # Plotting LSTM for Israel dataset
                plt.figure(figsize=(16, 5))
                plt.vlines(x=list(results_1.keys()), ymin=0, ymax=list(results_1.values()), colors='black', linewidth=1)
                plt.plot(list(results_1.keys()), list(results_1.values()), marker='o', linestyle='', color='black')
                plt.xlabel('Time series')
                plt.ylabel('RMSE')            
                plt.savefig('lstm_israel.pdf', format='pdf')
                plt.show()
                # Plotting LSTM for Candi dataset
                plt.figure(figsize=(16, 5))
                plt.vlines(x=list(results_2.keys()), ymin=0, ymax=list(results_2.values()), colors='black', linewidth=1)
                plt.plot(list(results_2.keys()), list(results_2.values()), marker='o',linestyle='', color='black')
                plt.xlabel('Time series')
                plt.ylabel('RMSE')
                plt.savefig('lstm_candi.pdf', format='pdf')
                plt.show()
                #Grid plotting LSTM for Israel dataset
                plt.figure(figsize=(5, 5))
                plt.vlines(x=list(results_1.keys()), ymin=0, ymax=list(results_1.values()), colors='black', linewidth=1)
                plt.plot(list(results_1.keys()), list(results_1.values()), marker='o',linestyle='', color='black')
                plt.xlabel('Time series')
                plt.title('RMSE')
                plt.savefig('grid_lstm_israel.pdf', format='pdf')
                plt.show()
                # Grid plotting LSTM for Candi dataset
                plt.figure(figsize=(5, 5))
                plt.vlines(x=list(results_2.keys()), ymin=0, ymax=list(results_2.values()), colors='black', linewidth=1)
                plt.plot(list(results_2.keys()), list(results_2.values()), marker='o',linestyle='', color='black')
                plt.xlabel('Time series')
                plt.title('RMSE')
                plt.savefig('grid_lstm_candi.pdf', format='pdf')
                plt.show()


               
                   

