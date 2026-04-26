import pandas as pd
import numpy as np


def load_data(train_file, normalized_train_file, test_file, normalized_test_file, test_with_missing_normalized_file):
    train_data = pd.read_csv(train_file)
    normalized_train_data = pd.read_csv(normalized_train_file)
    test_data = pd.read_csv(test_file)
    normalized_test_data = pd.read_csv(normalized_test_file)
    test_with_missing_normalized_data = pd.read_csv(test_with_missing_normalized_file)

    return train_data, normalized_train_data, test_data, normalized_test_data, test_with_missing_normalized_data


train_data, normalized_train_data, test_data, normalized_test_data, test_with_missing_normalized_data = load_data(
    "train.csv", "train_normalized_v2.csv", "test.csv", "test_normalized_v2.csv", "test_with_missing_normalized_v2.csv")


def knn(existing_data, test_data, k=3, distance_method='Manhattan', re_training=False, distance_threshold=None,
        weighted_voting=False):
    predictions = []

    def calculate_distance(x1, x2, distance_method):
        if distance_method == 'Euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif distance_method == 'Manhattan':
            return np.sum(np.abs(x1 - x2))
        elif distance_method == 'Chebyshev':
            return np.max(np.abs(x1 - x2))
        else:
            raise ValueError(
                "Invalid distance method. Valid distance methods are  'Euclidean', 'Manhattan', or 'Chebyshev'.")

    for idx, test_instance in test_data.iterrows():
        #print(idx)
        distances = []

        for _, train_instance in existing_data.iterrows():
            distance = calculate_distance(test_instance[1:], train_instance[1:], distance_method)

            if distance_threshold is None or distance <= distance_threshold:
                distances.append((train_instance, distance))

        distances.sort(key=lambda x: x[1])
        nearest_neighbors = distances[:k]

        if weighted_voting:
            votes = np.zeros(2)
            for neighbor, distance in nearest_neighbors:
                weight = 1 / (distance ** 2 + 1e-6)
                label = int(neighbor.iloc[0])
                votes[label] += weight

            prediction = np.argmax(votes)
        else:
            labels = [int(neighbor.iloc[0]) for neighbor, distance in nearest_neighbors]

            if labels != []:
                prediction = max(set(labels), key=labels.count)
        predictions.append(prediction)

        if re_training:
            test_instance_with_label = test_instance.copy()
            test_instance_with_label['Label'] = prediction
            existing_data = pd.concat([existing_data, test_instance_with_label.to_frame().T])

    return pd.Series(predictions)


def fill_missing_features(existing_data, test_data, k=3, distance_method='Manhattan', distance_threshold=None,
                          weighted_voting=False):
    def calculate_distance(x1, x2, distance_method):
        if distance_method == 'Euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif distance_method == 'Manhattan':
            return np.sum(np.abs(x1 - x2))
        else:
            raise ValueError("Invalid distance method. Valid distance methods are 'Euclidean' and 'Manhattan'.")

    def predict_missing_feature(test_instance, existing_data, k, distance_method, weighted_voting, index):
        ind = int(index[1:])

        distances = []
        for _, train_instance in existing_data.iterrows():
            #print(train_instance.iloc[0])
            distance = calculate_distance(test_instance[1:], train_instance[1:], distance_method)
            if distance_threshold is None or distance <= distance_threshold:
                distances.append((train_instance, distance))
        distances.sort(key=lambda x: x[1])
        nearest_neighbors = []
        for train_instance, distance in distances:

            if train_instance.iloc[0] == test_instance.iloc[0]:
                nearest_neighbors.append((train_instance, distance))
            if len(nearest_neighbors) == k:
                break

        if weighted_voting:
            weighted_sum = 0
            weight_sum = 0
            for train_instance, distance in nearest_neighbors:
                weight = 1 / (distance ** 2 + 1e-6)
                weighted_sum += weight * train_instance.iloc[ind]
                weight_sum += weight
            return weighted_sum / (weight_sum + 1e-6)
        else:
            weighted_sum = 0

            for train_instance, distance in nearest_neighbors:
                weighted_sum += train_instance.iloc[ind]
            return weighted_sum / len(nearest_neighbors)

    for idx, test_instance in test_data.iterrows():
        if pd.isnull(test_instance).any():
            missing_attribute = test_instance.index[test_instance.isnull()][0]
            new_attr = predict_missing_feature(test_instance, existing_data, k, distance_method, weighted_voting,
                                               missing_attribute)
            print(missing_attribute)
            test_data.at[idx, missing_attribute] = new_attr

    return test_data


data = fill_missing_features(normalized_train_data, test_with_missing_normalized_data)

predictions = knn(normalized_train_data, normalized_test_data)



'''
best_params = {}
min_errors = float('inf')

for k in range(3, 11):  
    for distance_method in ['Euclidean', 'Manhattan', 'Chebyshev']: 
        for re_training in [False, True]: 
            for weighted_voting in [False, True]:  
                errors = 0  

                predictions = knn(normalized_train_data, normalized_test_data, k=k, distance_method=distance_method, re_training=re_training,
                                  distance_threshold=None, weighted_voting=weighted_voting)
                for idx, prediction in enumerate(predictions):
                    actual_label = normalized_test_data.iloc[idx]['label']
                    if prediction != actual_label:
                        errors += 1 

                if errors < min_errors:
                    min_errors = errors
                    best_params = {'k': k, 'distance_method': distance_method, 're_training': re_training, 'weighted_voting': weighted_voting}

print("Best parameters:", best_params)
print("Minimum errors:", min_errors)'''
