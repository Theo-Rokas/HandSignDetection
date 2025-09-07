import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset (hand landmarks + labels) from pickle file
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Convert data and labels to NumPy arrays
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# Split dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,        # 20% of data used for testing
    shuffle=True,         # shuffle before splitting
    stratify=labels       # preserve class distribution
)

# Initialize Random Forest classifier
model = RandomForestClassifier()

# Train classifier on training data
model.fit(x_train, y_train)

# Predict labels for test dataset
y_predict = model.predict(x_test)

# Calculate accuracy of the model
score = accuracy_score(y_predict, y_test)
print(f'{score * 100:.2f}% of samples were classified correctly!')

# Save trained model to a pickle file
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)
