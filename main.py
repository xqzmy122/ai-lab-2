import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import PolynomialFeatures

df = pd.read_csv('train.csv') 
print("Форма датасета:", df.shape)
print(df.head())
print(df.info())

# Группа из PassengerId
df['Group'] = df['PassengerId'].apply(lambda x: int(x.split('_')[0]))
df.drop(['PassengerId', 'Name'], axis=1, inplace=True)

# Разбор Cabin
df['Deck'] = df['Cabin'].apply(lambda x: str(x).split('/')[0] if pd.notna(x) else np.nan)
df['Num'] = df['Cabin'].apply(lambda x: int(str(x).split('/')[1]) if pd.notna(x) and len(str(x).split('/')) > 1 else np.nan)
df['Side'] = df['Cabin'].apply(lambda x: str(x).split('/')[2] if pd.notna(x) and len(str(x).split('/')) > 2 else np.nan)
df.drop('Cabin', axis=1, inplace=True)

# Transported → int
df['Transported'] = df['Transported'].astype(int)

categorical_features = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side']
numerical_features_reg = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Group', 'Num']
numerical_features_class = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Group', 'Num']  # Age есть только для классификации

preprocessor_reg = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numerical_features_reg),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ])

preprocessor_class = ColumnTransformer(
    transformers=[
        ('num', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numerical_features_class),
        ('cat', Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]), categorical_features)
    ])

# --- Классификация: предсказываем Transported ---
X_class = df.drop('Transported', axis=1)
y_class = df['Transported']

X_train_c, X_temp_c, y_train_c, y_temp_c = train_test_split(X_class, y_class, test_size=0.3, random_state=42, stratify=y_class)
X_val_c, X_test_c, y_val_c, y_test_c = train_test_split(X_temp_c, y_temp_c, test_size=0.5, random_state=42, stratify=y_temp_c)

print(f"Train class: {X_train_c.shape[0]} ({100*X_train_c.shape[0]/len(df):.1f}%)")
print(f"Val class:   {X_val_c.shape[0]} ({100*X_val_c.shape[0]/len(df):.1f}%)")
print(f"Test class:  {X_test_c.shape[0]} ({100*X_test_c.shape[0]/len(df):.1f}%)")

# --- Регрессия: предсказываем Age ---
df_reg = df.dropna(subset=['Age'])  # Убираем строки, где Age = NaN
X_reg = df_reg.drop(['Age', 'Transported'], axis=1)
y_reg = df_reg['Age']

X_train_r, X_temp_r, y_train_r, y_temp_r = train_test_split(X_reg, y_reg, test_size=0.3, random_state=42)
X_val_r, X_test_r, y_val_r, y_test_r = train_test_split(X_temp_r, y_temp_r, test_size=0.5, random_state=42)

print(f"Train reg: {X_train_r.shape[0]} ({100*X_train_r.shape[0]/len(df_reg):.1f}%)")
print(f"Val reg:   {X_val_r.shape[0]} ({100*X_val_r.shape[0]/len(df_reg):.1f}%)")
print(f"Test reg:  {X_test_r.shape[0]} ({100*X_test_r.shape[0]/len(df_reg):.1f}%)")

# Классификация
X_train_c_pre = preprocessor_class.fit_transform(X_train_c)
X_val_c_pre = preprocessor_class.transform(X_val_c)
X_test_c_pre = preprocessor_class.transform(X_test_c)

# Регрессия
X_train_r_pre = preprocessor_reg.fit_transform(X_train_r)
X_val_r_pre = preprocessor_reg.transform(X_val_r)
X_test_r_pre = preprocessor_reg.transform(X_test_r)

print("\n=== РЕГРЕССИЯ: предсказание возраста ===")

# Линейная регрессия
lin_reg = LinearRegression()
lin_reg.fit(X_train_r_pre, y_train_r)
y_pred_test_lin = lin_reg.predict(X_test_r_pre)

print("Линейная регрессия:")
print(f"RMSE: {root_mean_squared_error(y_test_r, y_pred_test_lin):.2f}")
print(f"MAE:  {mean_absolute_error(y_test_r, y_pred_test_lin):.2f}")

# Ridge (L2)
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_r_pre, y_train_r)
y_pred_test_ridge = ridge.predict(X_test_r_pre)

print("\nRidge регрессия:")
print(f"RMSE: {root_mean_squared_error(y_test_r, y_pred_test_ridge):.2f}")
print(f"MAE:  {mean_absolute_error(y_test_r, y_pred_test_ridge):.2f}")

# График
plt.figure(figsize=(8,6))
plt.scatter(y_test_r, y_pred_test_ridge, alpha=0.4, color='blue')
plt.plot([y_test_r.min(), y_test_r.max()], [y_test_r.min(), y_test_r.max()], 'r--', lw=2)
plt.xlabel('Истинный возраст')
plt.ylabel('Предсказанный возраст')
plt.title('Ridge: Истинные vs Предсказанные (Age)')
plt.grid(True)
plt.show()

print("\n=== КЛАССИФИКАЦИЯ: предсказание Transported ===")

log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_c_pre, y_train_c)
y_pred_test_log = log_reg.predict(X_test_c_pre)

print("Логистическая регрессия (L2):")
print(f"Accuracy:  {accuracy_score(y_test_c, y_pred_test_log):.3f}")
print(f"Precision: {precision_score(y_test_c, y_pred_test_log):.3f}")
print(f"Recall:    {recall_score(y_test_c, y_pred_test_log):.3f}")
print(f"F1:        {f1_score(y_test_c, y_pred_test_log):.3f}")

# Матрица ошибок
cm = confusion_matrix(y_test_c, y_pred_test_log)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Предсказано')
plt.ylabel('Истинно')
plt.title('Матрица ошибок (Logistic Regression)')
plt.show()

# L1 регуляризация
log_reg_l1 = LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000)
log_reg_l1.fit(X_train_c_pre, y_train_c)
y_pred_l1 = log_reg_l1.predict(X_test_c_pre)
print("\nЛогистическая регрессия (L1):")
print(f"Accuracy: {accuracy_score(y_test_c, y_pred_l1):.3f}, F1: {f1_score(y_test_c, y_pred_l1):.3f}")