import pickle
from collections import Counter, defaultdict
import numpy as np
from dtaidistance import dtw
import matplotlib.pyplot as plt

#Set font properties to match Thesis
plt.rc('font', family='Times New Roman', size=20)

# Function to compute frequency correlation
def compute_frequency_correlation(state_sequence1, state_sequence2):
    count1 = Counter(state_sequence1)
    count2 = Counter(state_sequence2)
    total1 = sum(count1.values())
    total2 = sum(count2.values())
    frequency_ratios = defaultdict(dict)
    for state1 in count1:
        for state2 in count2:
            m1 = count1[state1] / total1
            m2 = count2[state2] / total2
            if m1 != 0 and m2 != 0:
                frequency_ratios[state1][state2] = 1 - abs(m1 - m2) 
    return frequency_ratios

# Function to calculate gap alignment correlation
def calculate_gap_alignment_correlation(df1, df2):
    alignment_correlations = defaultdict(dict)
    count1 = Counter(df1['state'])
    count2 = Counter(df2['state'])
    states1 = list(count1.keys())
    states2 = list(count2.keys())
    for state1 in states1:
        for state2 in states2:
            time_points1 = df1[df1['state'] == state1].index.tolist()
            time_points2 = df2[df2['state'] == state2].index.tolist()
            if len(time_points1) < 2 or len(time_points2) < 2:
                continue
            ref_length = len(time_points1)
            time_points2 = time_points2[:ref_length]
            gaps1 = np.diff(time_points1)
            gaps2 = np.diff(time_points2[:ref_length])
            gaps1_reshaped = gaps1.reshape(-1, 1)
            gaps2_reshaped = gaps2.reshape(-1, 1)
            distance = dtw.distance(gaps1_reshaped, gaps2_reshaped)
            alignment_correlations[state1][state2] = distance  
    return alignment_correlations

# Function to compute general correlation
def compute_general_correlation(frequency_ratios, alignment_correlations):
    general_correlations = defaultdict(dict)
    for state1 in alignment_correlations:
        for state2 in alignment_correlations[state1]:
            if state1 in frequency_ratios and state2 in frequency_ratios[state1]:
                f = frequency_ratios[state1][state2]
                g = alignment_correlations[state1][state2]
                gc = g / f
                general_correlations[state1][state2] = gc
    return general_correlations

# Function to process correlations with descending order and  assignment of the smallest GC
def process_correlation(reference_df, datasets, reference_name=None):
    results = {}
    average_gcs = {}
    reference_counts = Counter(reference_df['state'])
    sorted_reference_states = sorted(reference_counts, key=reference_counts.get, reverse=True)
    for name, other_df in datasets.items():
        frequency_ratios = compute_frequency_correlation(reference_df['state'], other_df['state'])
        alignment_correlations = calculate_gap_alignment_correlation(reference_df, other_df)
        general_correlations = compute_general_correlation(frequency_ratios, alignment_correlations)
        assigned_gcs = {}
        used_other_states = []
        gc_sum = 0
        for state1 in sorted_reference_states:
            available_gcs = {state2: gc for state2, gc in general_correlations[state1].items() if state2 not in used_other_states}
            if not available_gcs:
                available_gcs = {state2: gc for state2, gc in general_correlations[state1].items()}
            best_state2 = min(available_gcs, key=available_gcs.get)
            rounded_gc = int(round(available_gcs[best_state2]))
            assigned_gcs[state1] = (best_state2, rounded_gc)
            used_other_states.append(best_state2)
            gc_sum += rounded_gc
        results[name] = assigned_gcs
        average_gcs[name] = gc_sum / len(assigned_gcs)
    return results, average_gcs


#Main code
dataset_names_1 = ['Israel', 'Vicki','Yong','Alice']
datasets_1 = {}
for name in dataset_names_1:
    with open(f'Fox_office_{name}_df.pkl', 'rb') as f:
        datasets_1[name] = pickle.load(f)
reference_name_1 = "Israel"
reference_df_1 = datasets_1[reference_name_1]
results_1, average_gcs_1 = process_correlation(reference_df_1, datasets_1, reference_name=reference_name_1)
  
dataset_names_2 = ['Candi', 'Josefina', 'Elke','Almeda']
datasets_2 = {}
for name in dataset_names_2:
    with open(f'Hog_office_{name}_df.pkl', 'rb') as f:
        datasets_2[name] = pickle.load(f)
reference_name_2 = "Candi"
reference_df_2 = datasets_2[reference_name_2]
results_2, average_gcs_2 = process_correlation(reference_df_2, datasets_2, reference_name=reference_name_2)
     
# Plotting the average GC values dataset 1
plt.figure(figsize=(16, 5))
plt.vlines(x=list(average_gcs_1.keys()), ymin=0, ymax=list(average_gcs_1.values()), colors='black', linewidth=1)
plt.plot(list(average_gcs_1.keys()), list(average_gcs_1.values()), marker='o', linestyle='', color='black')
plt.title('pHMM')
plt.xlabel('Time series')
plt.ylabel('Average pattern-based correlation')
plt.savefig('pattern_based_correlation_israel.pdf', format='pdf')
plt.grid(True)
plt.show()

# Plot  average GC values dataset 2
plt.figure(figsize=(16, 5))
plt.vlines(x=list(average_gcs_2.keys()), ymin=0, ymax=list(average_gcs_2.values()), colors='black', linewidth=1)
plt.plot(list(average_gcs_2.keys()), list(average_gcs_2.values()),marker='o', linestyle='', color='black')
plt.title('pHMM')
plt.xlabel('Time series')
plt.ylabel('Average pattern-based correlation')
plt.savefig('pattern_based_correlattion_candi.pdf', format='pdf')
plt.grid(True)
plt.show()

# Plot  average GC values dataset 1
plt.figure(figsize=(5, 5))
plt.vlines(x=list(average_gcs_1.keys()), ymin=0, ymax=list(average_gcs_1.values()), colors='black', linewidth=1)
plt.plot(list(average_gcs_1.keys()), list(average_gcs_1.values()), marker='o', linestyle='', color='black')
plt.title('pHMM')
plt.xlabel('Time series')
plt.ylabel('Average pattern-based correlation')
plt.savefig('grid_pattern_based_correlattion_israel.pdf', format='pdf')
plt.grid(True)
plt.show()

# Plot  average GC values dataset 2
plt.figure(figsize=(5, 5))
plt.vlines(x=list(average_gcs_2.keys()), ymin=0, ymax=list(average_gcs_2.values()), colors='black', linewidth=1)
plt.plot(list(average_gcs_2.keys()), list(average_gcs_2.values()),marker='o', linestyle='', color='black')
plt.title('pHMM')
plt.xlabel('Time series')
plt.ylabel('Average pattern-based correlation')
plt.savefig('grid_pattern_based_correlattion_candi.pdf', format='pdf')
plt.grid(True)
plt.show()