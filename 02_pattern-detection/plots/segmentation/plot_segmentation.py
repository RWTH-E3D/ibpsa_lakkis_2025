# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#Set font properties to match Thesis
plt.rc('font', family='Times New Roman', size=20)

#Function initial segmentation (n/2)
def bottom_up(time_series):
    Seg_TS = [] 
    i = 0
    while i < len(time_series):
        if i + 1 < len(time_series):     
            Seg_TS.append((i, time_series.iloc[i:i+2]))
        else:
            Seg_TS.append((i, time_series.iloc[i:]))        
        i += 2  
    return Seg_TS

#Function fit linear polynomial
def fit_line(segment):
    x = np.arange(len(segment))
    y = segment.values.flatten()
    coefficients = np.polyfit(x, y, 1)
    line = np.poly1d(coefficients)
    return line, coefficients

#Function merge 2 adjacent segments
def merge_segments(segment1, segment2):
    merged_segment = pd.concat([segment1, segment2])
    line, _ = fit_line(merged_segment)
    return merged_segment, line

#Function calculate error between merged segment and fitted line
def calculate_error(segment1, segment2):
    merged_segment = pd.concat([segment1, segment2])
    line, _ = fit_line(merged_segment)
    x = np.arange(len(merged_segment))
    y = merged_segment.values.flatten()
    error = np.sum((line(x) - y) ** 2)
    return error

#Function update error value after merging
def update_merge_costs(index, segments, errors):
    if index > 0 and segments[index - 1] is not None and segments[index] is not None:
        errors[index - 1] = (calculate_error(segments[index - 1][1], segments[index][1]), index - 1)
    if index < len(segments) - 1 and segments[index] is not None and segments[index + 1] is not None:
        errors[index] = (calculate_error(segments[index][1], segments[index + 1][1]), index)
    
#Function Bottom up segmentation
def Bottom_Up_segmentation(T, max_error):
    Seg_TS = bottom_up(T)  
    merge_cost = []
    for i in range(len(Seg_TS) - 1):   
        error = calculate_error(Seg_TS[i][1], Seg_TS[i+1][1])
        merge_cost.append(error)    
    while min(merge_cost) < max_error:
        i = merge_cost.index(min(merge_cost))        
        merged_segment, _ = merge_segments(Seg_TS[i][1], Seg_TS[i+1][1])   
        Seg_TS[i] = (Seg_TS[i][0], merged_segment)     
        del Seg_TS[i+1]               
        if i > 0:
            merge_cost[i-1] = calculate_error(Seg_TS[i-1][1], Seg_TS[i][1])          
        if i < len(Seg_TS) - 1:
            merge_cost[i] = calculate_error(Seg_TS[i][1], Seg_TS[i+1][1])
        else:      
            merge_cost[i] = float('inf')           
        if i < len(merge_cost) - 1:
            del merge_cost[i+1]
    return Seg_TS

#Main code
Fox_office_Israel= pd.read_csv('Fox_office_Israel.csv', index_col=0, parse_dates=True)
mask_2017 = Fox_office_Israel.index.month.isin([1, 2, 3])
electricity_raw_2017 = Fox_office_Israel[mask_2017]
max_error_threshold = 1
segments = bottom_up(electricity_raw_2017)
segmented_time_series = Bottom_Up_segmentation(electricity_raw_2017, max_error_threshold)

# Plot time series for 3 months
plt.figure(figsize=(16, 5))
plt.title('Fox_office_Israel')
plt.plot(electricity_raw_2017, linewidth=1,color='black')
plt.xlabel('Date')
plt.ylabel('normalized Electricity consumption')
plt.savefig('fox_office_israel_3_months.pdf', format='pdf')
plt.show()

# Plot (n/2) time series
plt.figure(figsize=(16, 5))
plt.title('Fox_office_Israel')
for seg in segments:
    index, segment = seg
    plt.plot(segment.index, segment, linewidth=1,color='black')
plt.xlabel('Date')
plt.ylabel('normalized Electricity consumption')
plt.savefig('n_2_fox_office_israel.pdf', format='pdf')
plt.show()

#Plot segmented time series
plt.figure(figsize=(16, 5))
plt.title("Fox_office_Israel")  
for idx, segment in segmented_time_series:
    line, _ = fit_line(segment)
    x = np.arange(len(segment))
    plt.plot(segment.index, line(x), linewidth=1,color='black')
plt.xlabel('Date')
plt.ylabel('normalized Electricity consumption')
plt.savefig('segmented_fox_office_israel.pdf', format='pdf')
plt.show()



