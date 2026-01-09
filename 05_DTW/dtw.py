import pandas as pd
from dtaidistance import dtw
import matplotlib.pyplot as plt

#Set font properties to match Thesis
plt.rc('font', family='Times New Roman', size=20)

# Load Time series dataset 1
Fox_office_Israel = pd.read_csv('Fox_office_Israel.csv', index_col=0, parse_dates=True)
Fox_office_Alice = pd.read_csv('Fox_office_Alice.csv', index_col=0, parse_dates=True)
Fox_office_Yong = pd.read_csv('Fox_office_Yong.csv', index_col=0, parse_dates=True)
Fox_office_Vicki = pd.read_csv('Fox_office_Vicki.csv', index_col=0, parse_dates=True)

# Load Time series dataset 2
Hog_office_Candi = pd.read_csv('Hog_office_Candi.csv', index_col=0, parse_dates=True)
Hog_office_Josefina = pd.read_csv('Hog_office_Josefina.csv', index_col=0, parse_dates=True)
Hog_office_Almeda = pd.read_csv('Hog_office_Almeda.csv', index_col=0, parse_dates=True)
Hog_office_Elke = pd.read_csv('Hog_office_Elke.csv', index_col=0, parse_dates=True)

# Extract Reference values 1
ts_israel = Fox_office_Israel['Fox_office_Israel'].values

# Extract Reference values 2
ts_candi = Hog_office_Candi['Hog_office_Candi'].values


# Define the datasets with their corresponding column names for dataset 1
datasets_1 = {
    "Israel": ("Fox_office_Israel", Fox_office_Israel),
    "Vicki": ("Fox_office_Vicki", Fox_office_Vicki),
    "Yong": ("Fox_office_Yong", Fox_office_Yong),
    "Alice": ("Fox_office_Alice", Fox_office_Alice)

}

# Define the datasets with their corresponding column names for dataset 2
datasets_2 = {
    "Candi": ("Hog_office_Candi", Hog_office_Candi),
    "Josefina": ("Hog_office_Josefina", Hog_office_Josefina),
    "Elke": ("Hog_office_Elke", Hog_office_Elke),
    "Almeda": ("Hog_office_Almeda", Hog_office_Almeda)
}


# Define the reference time series 1
reference_name_1 = "Israel"
reference_ts_1 = ts_israel
results_1 = {}


# Define the reference time series 2
reference_name_2 = "Candi"
reference_ts_2 = ts_candi
results_2 = {}

# Calculate DTW distances for all other datasets relative to the reference dataset
for name, (col_name, df) in datasets_1.items():
    ts_1 = df[col_name].values
    distance_1 = dtw.distance(reference_ts_1, ts_1)
    results_1[name] = distance_1

for name, (col_name, df) in datasets_2.items():
    ts_2 = df[col_name].values
    distance_2 = dtw.distance(reference_ts_2, ts_2)
    results_2[name] = distance_2

# Plotting DTW distanc for Israel dataset
plt.figure(figsize=(16, 5))
plt.vlines(x=list(results_1.keys()), ymin=0, ymax=list(results_1.values()), colors='black', linewidth=1)
plt.plot(list(results_1.keys()), list(results_1.values()), marker='o', linestyle='', color='black')
plt.xlabel('Time series')
plt.ylabel('DTW distance to refrence time series')
plt.savefig('dtw_israel.pdf', format='pdf')
plt.grid(True)
plt.show()

# Plotting DTW distanc for Israel dataset
plt.figure(figsize=(16, 5))
plt.vlines(x=list(results_2.keys()), ymin=0, ymax=list(results_2.values()), colors='black', linewidth=1)
plt.plot(list(results_2.keys()), list(results_2.values()), marker='o',linestyle='', color='black')
plt.xlabel('Time series')
plt.ylabel('DTW distance to refrence time series')
plt.savefig('dtw_candi.pdf', format='pdf')
plt.grid(True)
plt.show()


# Plotting DTW distanc for Israel dataset
plt.figure(figsize=(5, 5))
plt.vlines(x=list(results_1.keys()), ymin=0, ymax=list(results_1.values()), colors='black', linewidth=1)
plt.plot(list(results_1.keys()), list(results_1.values()), marker='o',linestyle='', color='black')
plt.xlabel('Time series')
plt.title('DTW')
plt.savefig('grid_dtw_israel.pdf', format='pdf')
plt.grid(True)
plt.show()

# Plotting DTW distanc for Israel dataset
plt.figure(figsize=(5, 5))
plt.vlines(x=list(results_2.keys()), ymin=0, ymax=list(results_2.values()), colors='black', linewidth=1)
plt.plot(list(results_2.keys()), list(results_2.values()), marker='o',linestyle='', color='black')
plt.xlabel('Time series')
plt.title('DTW')
plt.savefig('grid_dtw_candi.pdf', format='pdf')
plt.grid(True)
plt.show()