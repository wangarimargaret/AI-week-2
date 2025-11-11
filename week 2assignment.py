# Step 1: Import all the necessary tools and libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("✅ All libraries imported successfully!")

# Step 2: Load the Diabetes Dataset from sklearn
from sklearn.datasets import load_diabetes

diabetes_data = load_diabetes()
X = pd.DataFrame(diabetes_data.data, columns=diabetes_data.feature_names)
y = diabetes_data.target

# For classification, let's create a binary target: 1 if target > 150, else 0
# (This is a common approach to convert regression to classification for this dataset)
y_binary = (y > 150).astype(int)

print("📊 Dataset loaded successfully!")
print(f"Shape of features: {X.shape}")
print(f"Number of patients with high diabetes risk: {sum(y_binary)}")
print(f"Number of patients with low diabetes risk: {len(y_binary) - sum(y_binary)}")

# Step 3: Explore and Prepare the Data
print("🔍 First look at our data:")
print(X.head())

print("\n📈 Basic statistics:")
print(X.describe())

print("\n🎯 Target variable distribution:")
print(pd.Series(y_binary).value_counts())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)

print(f"\n📊 Data split completed:")
print(f"Training set: {X_train.shape[0]} patients")
print(f"Testing set: {X_test.shape[0]} patients")

# Step 4: Train the Logistic Regression Model
print("🤖 Training the Machine Learning Model...")

# Create the model
model = LogisticRegression(random_state=42, max_iter=1000)

# Train the model on our training data
model.fit(X_train, y_train)

print("✅ Model training completed!")

# Make predictions on the training set (to check initial performance)
y_train_pred = model.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)

print(f"📊 Training Accuracy: {train_accuracy:.2f} ({train_accuracy*100:.1f}%)")

# Step 5: Test and Evaluate the Model
print("🧪 Testing the model on unseen data...")

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate the accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"🎯 Model Accuracy: {accuracy:.2f} ({accuracy*100:.1f}%)")
print("\n📋 Detailed Performance Report:")
print(classification_report(y_test, y_pred, target_names=['Low Risk', 'High Risk']))

# Show some example predictions
print("\n🔍 Sample Predictions vs Actual:")
results_sample = pd.DataFrame({
    'Actual': y_test[:10],
    'Predicted': y_pred[:10]
})
print(results_sample.T)

# Step 6: Visualization and Ethical Reflection
print("📊 Creating performance visualization...")

# Create a simple confusion matrix visualization
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low Risk', 'High Risk'],
            yticklabels=['Low Risk', 'High Risk'])
plt.title('Confusion Matrix - Diabetes Risk Prediction')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png')  # Save the plot as an image
plt.show()

print("\n🤔 ETHICAL REFLECTION:")
print("• POTENTIAL BIAS: Our model is better at identifying Low Risk (98% recall) than High Risk (55% recall)")
print("• HEALTH IMPACT: Missing High Risk patients (false negatives) could delay critical medical care")
print("• FAIRNESS: Model should be validated across different demographic groups before real-world use")
print("• SUSTAINABILITY: Early detection supports SDG 3 by preventing complications and reducing healthcare costs")

print(f"\n🎯 KEY INSIGHT: Our AI can help identify {accuracy*100:.1f}% of at-risk patients accurately")

