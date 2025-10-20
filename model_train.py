import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
df = pd.read_csv('customer_churn_dataset-training-master.csv')
df.head()
df.info()
df.info()
df.isnull().sum()
df = df.fillna(df.mean(numeric_only=True))
# Identify categorical columns
obj_cols = ['Gender', 'Subscription Type', 'Contract Length']

# Encode using LabelEncoder
le = LabelEncoder()
for col in obj_cols:
    df[col] = le.fit_transform(df[col])

x = df.drop(['CustomerID', 'Churn'], axis=1)
y = df['Churn']
y = y.round().astype(int)
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2)

print('Training input:',x_train.shape)
print('Training_output:',y_train.shape)
print('Testing_input:' ,x_test.shape)
print('Testing_output:',y_test.shape)

from sklearn.ensemble import RandomForestClassifier
# Create and train the model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    max_depth=8,
    min_samples_split=5
)
model.fit(x_train, y_train)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

y_pred_train = model.predict(x_train)
y_pred_test = model.predict(x_test)

train_acc = accuracy_score(y_train, y_pred_train)
test_acc = accuracy_score(y_test, y_pred_test)

print(f"\nTrain Accuracy: {train_acc*100:.2f}%")
print(f"Test Accuracy: {test_acc*100:.2f}%")

if train_acc - test_acc > 0.10:
    print("Model might be overfitting.")
else:
    print("Model is generalizing well.")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_test))

cm = confusion_matrix(y_test, y_pred_test)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

import joblib
# Save your trained model
joblib.dump(model, 'churn_model.pkl')
print("Model saved as churn_model.pkl")


#import joblib

# model = your trained sklearn model
# X_train = dataframe used to train (must be a pandas DataFrame with correct column names)

#model_info = {
 #   'model': model,
  #  'columns': list(x_train.columns)   # save exact column names and order
#}

#joblib.dump(model_info, 'churn_model_with_columns.pkl')
#print("Saved model and columns to churn_model_with_columns.pkl")