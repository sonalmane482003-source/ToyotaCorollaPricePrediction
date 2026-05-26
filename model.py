import pandas as pd

# Read Dataset
df = pd.read_csv('dataset/ToyotaCorolla.csv')

# Display first 5 rows
print(df.head())

# Dataset Information
print(df.info())

# Check null values
print(df.isnull().sum())

# Remove null values
df.dropna(inplace=True)

print("Null values removed successfully")

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df['Fuel_Type'] = encoder.fit_transform(df['Fuel_Type'])

df['Color'] = encoder.fit_transform(df['Color'])

df['Model'] = encoder.fit_transform(df['Model'])

print(df.head())

# Features and Target

X = df.drop('Price', axis=1)

y = df['Price']

print(X.head())

print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Test Split Completed")

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor()

model.fit(X_train, y_train)

print("Model Trained Successfully")

prediction = model.predict(X_test)

print(prediction[:5])

from sklearn.metrics import r2_score

score = r2_score(y_test, prediction)

print("Accuracy:", score)

import pickle

pickle.dump(model, open('models/best_model.pkl', 'wb'))

print("Model Saved Successfully")