import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load the dataset 

df = pd.read_csv("data/student_data.csv")

# Add Features
x = df[
    [
        "study_hours",
        "attendance",
        "previous_score"
    ]
]

# target 
y = df["result"]

# Split the data
x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Create the model
model = LogisticRegression()


# Train the model
model.fit(x_train,y_train)


# Test the model 
y_pred = model.predict(x_test)


# Acuracy 
accuracy = accuracy_score(
    y_test,
    y_pred
)

print("Model Accuracncy : ",accuracy)


# Save the model
joblib.dump(
    model,
    "model/model.pkl"
)

print("Model saved successfully!") 


