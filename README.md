# Ford Car Price Prediction

## Purpose
The primary objective of this project is to build a machine learning pipeline capable of predicting the prices of Ford cars based on a variety of features including the model, year of production, transmission type, mileage, fuel type, tax, miles per gallon (mpg), and engine size.

## Dataset
The dataset utilized for this project is the `ford-car-price-prediction` dataset, sourced directly from Kaggle using the `kagglehub` library. It contains over 17,000 records of used Ford cars with 9 distinct attributes.

## Libraries and Tools Used
- **Pandas**: Used for data ingestion, manipulation, and summary statistics.
- **NumPy**: Used for numerical computations.
- **Matplotlib & Seaborn**: Utilized for Exploratory Data Analysis (EDA) and plotting data distributions (e.g., boxplots, correlation heatmaps).
- **Scikit-Learn**: Employed for splitting the data, training the machine learning models, and evaluating their performance.
- **Kagglehub**: Used for downloading the dataset programmatically.

## Techniques and Approaches

### 1. Exploratory Data Analysis (EDA)
Initial analysis involved checking the shape, data types, and identifying any missing values within the dataset. Summary statistics were generated to understand the scale and spread of features like price, mileage, and mpg. Visualizations were heavily relied upon to find patterns:
- **Histograms/KDE plots** to observe the distribution of car prices.
- **Correlation Heatmaps** to identify multicollinearity among numeric continuous features.
- **Boxplots** to analyze the relationship between categorical/ordinal variables (like year) and the target variable (price).

### 2. Data Preprocessing
The dataset contains categorical features which required numerical transformation before model training. Two different encoding techniques were utilized and compared:
- **One-Hot Encoding**: Used to convert nominal categorical variables into binary dummy variables.
- **Label Encoding**: Used to convert categorical features into numeric labels.

After encoding, the dataset features were separated into independent variables (X) and the dependent target variable (y, price). The data was then split into training and testing subsets using a standard train-test split (e.g., 67% training, 33% testing) to ensure models could be validated on unseen data.

### 3. Modeling
A **Linear Regression** approach was selected to predict the continuous price variable. The model was fitted onto the training data to learn the linear relationships between the predictors (mileage, engine size, etc.) and the car price. 

### 4. Evaluation
To quantify how well the Linear Regression model performed, the predictions on the test set were compared against the actual values using the **R-squared (R2) score**. Furthermore, the **Adjusted R-squared score** was computed to account for the number of predictors in the model, providing a more robust measure of goodness-of-fit. The evaluations yielded Adjusted R2 scores indicating a strong explanatory power of the models (up to ~0.838).
