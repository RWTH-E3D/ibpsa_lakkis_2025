# Import libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

#Set font properties to match Thesis
plt.rc('font', family='Times New Roman', size=20)

#Import Dataset
electricity_raw = pd.read_csv("C:/Users/omarl/OneDrive/Dokumente/Ellakkis_submission/pre-processing/electricity.txt",index_col=0)

#Set datetime as index
electricity_raw.index = pd.to_datetime(electricity_raw.index)

#Choose only Year 2017 for further processing
mask_2017 = (electricity_raw.index.year == 2017)
electricity_raw_2017 = electricity_raw[mask_2017]

#Plot a Building with missing values
Cockatoo_utility_Kimiko = electricity_raw_2017["Cockatoo_utility_Kimiko"]
plt.figure(figsize=(16, 5))
plt.plot(Cockatoo_utility_Kimiko, linewidth=1,color='black') 
plt.xlabel('Date')
plt.ylabel('Electricity consumption (kWh)')
plt.savefig('missing_values.pdf', format='pdf')
plt.show()

#Plot a Building with zero values
Mouse_health_Estela = electricity_raw_2017["Mouse_health_Estela"]
plt.figure(figsize=(16, 5))
plt.plot(Mouse_health_Estela, linewidth=1,color='black') 
plt.xlabel('Date')
plt.ylabel('Electricity consumption (kWh)')
plt.savefig('zero_values.pdf', format='pdf')
plt.show()

#Replace zero values with NAN
electricity_zero= electricity_raw_2017.replace(0, np.nan)

#Identify outliers and replace them with NAN values using IQR 
def identify_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return (series < lower_bound) | (series > upper_bound)
for column in electricity_zero.columns:
        outliers_mask = identify_outliers(electricity_zero[column])
        electricity_zero.loc[outliers_mask, column] = pd.NA
        
#Interpolate 2 hours gap 
buildings_interpolate = electricity_zero.interpolate(method='time', limit=2, limit_direction='both')

#Drop all columns still containing NAN values
buildings_cleaned = buildings_interpolate.dropna(axis=1)

#Normalize the new dataset
scaler=MinMaxScaler()
data_values = buildings_cleaned.values
normalized_data = scaler.fit_transform(data_values)
buildings_cleaned_final= pd.DataFrame(normalized_data, columns=buildings_cleaned.columns, index=buildings_cleaned.index)

#Choose 5 office Buildings from the same region
selected_buildings = ['Fox_office_Israel','Fox_office_Yong','Fox_office_Vicki', 'Fox_office_Carson','Fox_office_Alice' ]
Fox_office_df=buildings_cleaned_final[selected_buildings]
Fox_office_Israel =Fox_office_df["Fox_office_Israel"]
Fox_office_Alice =Fox_office_df["Fox_office_Alice"]
Fox_office_Vicki =Fox_office_df["Fox_office_Vicki"]
Fox_office_Carson =Fox_office_df["Fox_office_Carson"]
Fox_office_Yong =Fox_office_df["Fox_office_Yong"]

#Save the timeseries as csv file for further process later
Fox_office_Israel.to_csv('Fox_office_Israel.csv')
Fox_office_Alice.to_csv('Fox_office_Alice.csv')
Fox_office_Vicki.to_csv('Fox_office_Vicki.csv')
Fox_office_Carson.to_csv('Fox_office_Carson.csv')
Fox_office_Yong.to_csv('Fox_office_Yong.csv')

#Choose 4 further office Buildings from the same region
selected_buildings_ = ['Hog_office_Candi','Hog_office_Josefina','Hog_office_Elke', 'Hog_office_Almeda']
Hog_office_df=buildings_cleaned_final[selected_buildings_]
Hog_office_Candi =Hog_office_df["Hog_office_Candi"]
Hog_office_Josefina =Hog_office_df["Hog_office_Josefina"]
Hog_office_Elke =Hog_office_df["Hog_office_Elke"]
Hog_office_Almeda =Hog_office_df["Hog_office_Almeda"]

#Save the timeseries as csv file for further process later
Hog_office_Candi.to_csv('Hog_office_Candi.csv')
Hog_office_Josefina.to_csv('Hog_office_Josefina.csv')
Hog_office_Elke.to_csv('Hog_office_Elke.csv')
Hog_office_Almeda.to_csv('Hog_office_Almeda.csv')

#Plot Reference time series Fox_office_Israel
Fox_office_Israel = buildings_cleaned_final["Fox_office_Israel"]
plt.figure(figsize=(16, 5))
plt.title("Fox_office_Israel") 
plt.plot(Fox_office_Israel, linewidth=1,color='black') 
plt.xlabel('Date')
plt.ylabel('Electricity consumption (kWh)')
plt.savefig('Fox_office_Israel.pdf', format='pdf')
plt.show()

#Plot Reference time series Hog_office_Candi
Hog_office_Candi = buildings_cleaned_final["Hog_office_Candi"]
plt.figure(figsize=(16, 5))
plt.title("Hog_office_Candi") 
plt.plot(Hog_office_Candi, linewidth=1,color='black') 
plt.xlabel('Date')
plt.ylabel('Electricity consumption (kWh)')
plt.savefig('Hog_office_Candi.pdf', format='pdf')
plt.show()