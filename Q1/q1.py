# Christian Ricci - 105669212 - Assignment 2 - Question 1
#
# In Folder Q1, there is a dataset in which we aim to estimate the house price using two features: the number of bedrooms and the basement area.
# Use Multiple Linear Regression for this task. Display the coefficients of the model and calculate the MAE (Mean Absolute Error) and MSE (Mean Squared Error). 
# Search about RMSE (Root Mean Squared Error) and explain the trade-offs between these metrics. Finally report RMSE score of your model.
# Perform this task using both LinearRegression and SGDRegressor.
# Additionally, study the MAPE (Mean Absolute Percentage Error) metric using this link, and apply it to evaluate your model.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, mean_absolute_percentage_error

df = pd.read_csv("Q1/house_price.csv")

x = df[['bedroom', 'size']]
y = df['price']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Linear Regression Model
lr_regression_model = LinearRegression()
lr_regression_model.fit(x_train, y_train)

lr_y_pred = lr_regression_model.predict(x_test)

lr_mae = mean_absolute_error(y_test, lr_y_pred)
lr_mse = mean_squared_error(y_test, lr_y_pred)
lr_rmse = root_mean_squared_error(y_test, lr_y_pred)
lr_mape = mean_absolute_percentage_error(y_test, lr_y_pred)

print("")
print("Multiple Linear Regression")
print("---------------------------------")
print("Mean Absolute Error: ", lr_mae)
print("Mean Squared Error: ", lr_mse)
print("Root Mean Squared Error: ", lr_rmse)
print("Mean Absolute Percentage Error: ", lr_mape)
print("Coefficients: ", lr_regression_model.coef_)
print("Intercept: ", lr_regression_model.intercept_)

# SGD Regressor Model
sc = StandardScaler()
x_train_scaled = sc.fit_transform(x_train)
x_test_scaled = sc.transform(x_test)

sgd_regression_model = SGDRegressor(max_iter=1000, tol=1e-3)
sgd_regression_model.fit(x_train_scaled, y_train)

sgd_y_pred = sgd_regression_model.predict(x_test_scaled)

sgd_mae = mean_absolute_error(y_test, sgd_y_pred)
sgd_mse = mean_squared_error(y_test, sgd_y_pred)
sgd_rmse = root_mean_squared_error(y_test, sgd_y_pred)
sgd_mape = mean_absolute_percentage_error(y_test, sgd_y_pred)

print("")
print("SGD Regressor")
print("---------------------------------")
print("Mean Absolute Error: ", sgd_mae)
print("Mean Squared Error: ", sgd_mse)
print("Root Mean Squared Error: ", sgd_rmse)
print("Mean Absolute Percentage Error: ", sgd_mape)
print("Coefficients: ", sgd_regression_model.coef_)
print("Intercept: ", sgd_regression_model.intercept_)
print("")

# Trade-Offs Between Metrics:
#
# - MAE: Instead of squaring the errors, it takes the absolute value of the differences between predicted and actual values. Less sensitive to outliers.
# - MSE: Measures the average of the squared differences between predicted and actual values. Downfall are outliers.
# - RMSE: Sensitive to outliers, overfitting and scale but provides a clear interpretation for the overall error.
# - MAPE: Ideal in cases with little to no outliers, values near zero, values at zero and low volumes of data. Percentage equivalent of MAE.
#
# References:
# - https://statisticsbyjim-com.webpkgcache.com/doc/-/s/statisticsbyjim.com/regression/root-mean-square-error-rmse/
# - https://arize.com/blog-course/mean-absolute-percentage-error-mape-what-you-need-to-know/
# - https://medium.com/@nirajan.acharya777/choosing-between-mean-squared-error-mse-and-mean-absolute-error-mae-in-regression-a-deep-dive-c16b4eeee603