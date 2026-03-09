import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. יצירת דאטה-סט דמי (Synthetic Data)
# במציאות נטען קובץ כמו "USA_Housing.csv"
data = {
    'Square_Feet': [1500, 2000, 1200, 2500, 1800, 2200, 1300, 2800, 1600, 2400],
    'Rooms': [3, 4, 2, 5, 3, 4, 2, 5, 3, 4],
    'Age_of_House': [10, 5, 20, 2, 12, 7, 15, 1, 11, 4],
    'Price': [300000, 400000, 250000, 500000, 350000, 420000, 270000, 550000, 320000, 470000]
}

df = pd.DataFrame(data)

# 2. הפרדת משתנים (Features vs Target)
X = df[['Square_Feet', 'Rooms', 'Age_of_House']] # המשתנים המשפיעים
y = df['Price'] # מה שאנחנו רוצים לחזות

# 3. חלוקה לאימון ובדיקה
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. יצירת ואימון המודל
model = LinearRegression()
model.fit(X_train, y_train)

# 5. הערכת המודל
predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Squared Error: {mse}")
print(f"R-squared Score (Accuracy): {r2 * 100:.2f}%")

# 6. חיזוי מחיר לדירה חדשה בצורה נכונה
# במקום מערך נומפי, נשתמש ב-DataFrame עם שמות העמודות המקוריים
new_house_data = pd.DataFrame([[2100, 4, 6]], columns=['Square_Feet', 'Rooms', 'Age_of_House'])
predicted_price = model.predict(new_house_data)

print(f"\nPredicted price for the new house: ${predicted_price[0]:,.2f}")