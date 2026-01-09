# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict
import math
from hmmlearn import hmm
import seaborn as sns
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

#Function compute segments features matrix
def compute_feature_matrix(segmented_time_series):
    features = []
    for idx, segment in segmented_time_series:
        _, coefficients = fit_line(segment)
        length = len(segment)
        slope = coefficients[0]
        features.append([length, slope])
    return features


#Function initialize each segments feature  as its own cluster
def initialize_clusters(features):
    return [[feature] for feature in features]


#Function calculate the relative error of a cluster
def calculate_relative_error(cluster):
    num_segments = len(cluster)
    if num_segments == 0:
        return 0
    avg_length = sum([segment[0] for segment in cluster]) / num_segments
    avg_slope = sum([segment[1] for segment in cluster]) / num_segments
    total_relative_error = 0
    for segment in cluster:
        length_error = ((segment[0] - avg_length) / avg_length) ** 2
        slope_error = ((segment[1] - avg_slope) / avg_slope) ** 2
        total_relative_error += length_error + slope_error
    
    relative_error = total_relative_error / num_segments
    return relative_error


#Function calculate the entropy between clusters
def calculate_entropy(cluster_index, transitions, num_clusters):
    transition_counts = defaultdict(int)
    for from_cluster, to_cluster in transitions:
        if from_cluster == cluster_index:
            transition_counts[to_cluster] += 1
    total_transitions = sum(transition_counts.values())
    if total_transitions == 0:
        return 0
    transition_probabilities = {j: transition_counts[j] / total_transitions for j in range(num_clusters)}
    entropy = 0
    for j in transition_probabilities:
        p_ji = transition_probabilities[j]
        if p_ji > 0:
            entropy += p_ji * math.log(p_ji)
    return -entropy


#Function find candidate cluster
def find_candidate_cluster(clusters, current_cluster_index, relative_error_threshold):
    current_cluster = clusters[current_cluster_index]
    candidate_cluster = None
    min_relative_error = float('inf')
    for i, cluster in enumerate(clusters):
        if i != current_cluster_index:
            merged_cluster = current_cluster + cluster
            relative_error = calculate_relative_error(merged_cluster)
            if relative_error < min_relative_error and relative_error < relative_error_threshold:
                min_relative_error = relative_error
                candidate_cluster = i
    return candidate_cluster

#Function merge clusters
def merge_clusters(clusters, transitions, relative_error_threshold, num_clusters):
    while True:
        min_entropy = float('inf')
        clusters_to_merge = None
        for i in range(len(clusters)):
            candidate_cluster_index = find_candidate_cluster(clusters, i, relative_error_threshold)
            if candidate_cluster_index is not None:
                entropy = calculate_entropy(i, transitions, num_clusters)
                if entropy < min_entropy:
                    min_entropy = entropy
                    clusters_to_merge = (i, candidate_cluster_index)
        if clusters_to_merge is None:
            break
        i, j = clusters_to_merge
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
        num_clusters = len(clusters)
    clusters = [cluster for cluster in clusters if len(cluster) > 10]    
    return clusters

#Function Greedy_clustering
def greedy_clustering(features, transitions, relative_error_threshold):
    clusters = initialize_clusters(features)
    num_clusters = len(clusters)
    clusters = merge_clusters(clusters, transitions, relative_error_threshold, num_clusters)    
    return clusters

#Function to calculate mean and covariance of lengths and slopes for each cluster
def calculate_mean_and_covariance(clusters):
    cluster_stats = []
    for cluster in clusters:
        mean_vector = np.mean(cluster, axis=0)        
        cov_matrix = np.cov(cluster, rowvar=False)        
        cluster_stats.append({
            "mean": mean_vector,
            "covariance": cov_matrix
        })
    
    return cluster_stats


#Function to calculate initial probabilities
def calculate_initial_probabilities(num_clusters):
    return np.full(num_clusters, 1 / num_clusters)

#Function to calculate transition probabilities
def calculate_transition_probabilities(segment_sequences, num_clusters):
    transition_counts = np.zeros((num_clusters, num_clusters))
    for sequence in segment_sequences:
        for i in range(len(sequence) - 1):
            current_state = sequence[i]
            next_state = sequence[i + 1]
            transition_counts[current_state][next_state] += 1
    transition_probabilities = np.zeros((num_clusters, num_clusters))
    for i in range(num_clusters):
        total_transitions = np.sum(transition_counts[i])
        if total_transitions > 0:
            transition_probabilities[i] = transition_counts[i] / total_transitions
        else:
            transition_probabilities[i] = np.zeros(num_clusters) 
    return transition_probabilities

#Function to learn a state sequence
def build_state_sequence(lines, clusters):
    state_sequence = []
    for line in lines:
        for cluster_id, cluster_lines in clusters.items():
            if line in cluster_lines:
                state_sequence.append(cluster_id)
                break
    return state_sequence

#Function initialize and train pHMM
def initialize_and_train_hmm(features, initial_probabilities, transition_probabilities, combined_means, covariance_matrices):
    num_clusters = len(initial_probabilities)
    model = hmm.GaussianHMM(n_components=num_clusters, covariance_type="full", init_params='', tol=1e-3, n_iter=100, verbose=True, algorithm='viterbi')    
    model.startprob_ = initial_probabilities
    model.transmat_ = transition_probabilities
    model.means_ = combined_means
    model.covars_ = covariance_matrices    
    X = np.array(features)
    model.fit(X)   
    state_sequence = model.predict(X)
    log_probability = model.score(X)
    return model, state_sequence, log_probability

#Function to extract segments
def extract_fitted_lines(segments):
    fitted_lines = []
    for index, (start_index, segment) in enumerate(segments, start=1):
        end_index = start_index + len(segment) - 1
        segment_length = end_index - start_index + 1
        fitted_lines.append({
            'segment': index,
            'length': segment_length
        })
    return pd.DataFrame(fitted_lines)

#Main code
Fox_office_Israel= pd.read_csv('Fox_office_Israel.csv', index_col=0, parse_dates=True)
max_error_threshold = 1
segmented_time_series = Bottom_Up_segmentation(Fox_office_Israel, max_error_threshold)
features = compute_feature_matrix(segmented_time_series)
transitions = [(i, i + 1) for i in range(len(features) - 1)]
relative_error_threshold = 1
clusters = greedy_clustering(features, transitions, relative_error_threshold)
for i, cluster in enumerate(clusters):
    num_segments = len(cluster)
    relative_error = calculate_relative_error(cluster)
    entropy = calculate_entropy(i, transitions, len(clusters))
cluster_c = [len(cluster) for cluster in clusters]
cluster_n = [str(i) for i in range(len(clusters))]
cluster_dict = {i: cluster for i, cluster in enumerate(clusters)}
state_sequences = build_state_sequence(features, cluster_dict)
num_clusters = len(clusters)
initial_probabilities = calculate_initial_probabilities(num_clusters)
transition_probabilities = calculate_transition_probabilities([state_sequences], num_clusters)


# Plot Initial probabilites
plt.figure(figsize=(16, 5))
plt.bar(cluster_n, initial_probabilities,color='black')
plt.xlabel('States')
plt.ylabel('Initial Probability')
plt.savefig('initial_probability.pdf', format='pdf')
plt.show()

# Plot Initial state sequence
plt.figure(figsize=(16, 5))
plt.plot(range(len(state_sequences)), state_sequences, marker='o', linestyle='-',linewidth=1,color='black')
plt.yticks([0,1,2,3], ['State 0', 'State 1','State 2','State 3'])
plt.xlabel('Segment')
plt.ylabel('State')
plt.savefig('intial_transition.pdf', format='pdf')
plt.show()

# Plot Final state sequence
sns.heatmap(transition_probabilities, annot=True, cmap='Greys', xticklabels=cluster_n, yticklabels=cluster_n)
plt.subplots_adjust(bottom=0.2)
plt.xlabel('To State')
plt.ylabel('From State')
plt.savefig('initial_Transition_probability.pdf', format='pdf')
plt.show()

cluster_stats = calculate_mean_and_covariance(clusters)
combined_means = np.array([stats['mean'] for stats in cluster_stats])
covariance_matrices = np.array([stats['covariance'] for stats in cluster_stats])
print('Initial means',combined_means)
print('Initial covariance',covariance_matrices)

model, state_sequence, log_probability = initialize_and_train_hmm(features, initial_probabilities, transition_probabilities, combined_means, covariance_matrices)
print('final means',model.means_)
print('final covariances',model.covars_)




# Plot Initial probabilites
plt.figure(figsize=(16, 5))
plt.bar(cluster_n, model.startprob_,color='black')
plt.xlabel('States')
plt.ylabel('final Initial Probability')
plt.savefig('optimal_initial_probability.pdf', format='pdf')
plt.show()

# Plot Final state sequence
plt.figure(figsize=(16, 5))
plt.plot(range(len(state_sequence)), state_sequence, marker='o', linestyle='-',linewidth=1,color='black')
plt.yticks([0,1,2,3], ['State 0', 'State 1','State 2','State 3'])
plt.xlabel('Segment')
plt.ylabel('State')
plt.savefig('final_transition.pdf', format='pdf')
plt.show()

# Plot Final state sequence
sns.heatmap(model.transmat_, annot=True, cmap='Greys', xticklabels=cluster_n, yticklabels=cluster_n)
plt.subplots_adjust(bottom=0.2)
plt.xlabel('To State')
plt.ylabel('From State')
plt.savefig('Transition_probability.pdf', format='pdf')
plt.show()


