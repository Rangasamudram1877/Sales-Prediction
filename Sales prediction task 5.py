import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

url = "https://raw.githubusercontent.com/ybifoundation/Dataset/main/Advertising.csv"
data = pd.read_csv(url)

print("Dataset Preview:")
print(data.head())

X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

print("\n------ Sales Prediction ------")

tv = float(input("Enter TV advertising budget: "))
radio = float(input("Enter Radio advertising budget: "))
newspaper = float(input("Enter Newspaper advertising budget: "))

new_data = pd.DataFrame({
    'TV':[tv],
    'Radio':[radio],
    'Newspaper':[newspaper]
})

prediction = model.predict(new_data)

print("\nPredicted Sales:", prediction[0])
