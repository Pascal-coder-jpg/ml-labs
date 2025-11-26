import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

#Загрузить данные с Kaggle
print("===ЗАГРУЗКА ДАННЫХ ===")
df = pd.read_csv('data/train.csv')

#Вывести данные из датасета на экран
print("===ВЫВОД ДАННЫХ===")
print(df.head())

# Получить количество пропущенных значений для каждого столбца
print("===ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ ===")
missing_values = df.isnull().sum()
print(missing_values)

#Заполнить пропущенные значения и показать, что они заполнены
print("===ЗАПОЛНЕНИЕ ПРОПУЩЕННЫХ ЗНАЧЕНИЙ===")

#мода
categorical_columns = df.select_dtypes(include=['object']).columns
for col in categorical_columns:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"Заполнено {col} модой: {mode_val}")

#медиана/среднее
numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns
for col in numeric_columns:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"Заполнено {col} медианой: {median_val}")

#Показать,что пропущенных значений нет
print("Проверка после заполнения:")
print(df.isnull().sum())

#Провести нормализацию данных
print("===НОРМАЛИЗАЦИЯ ДАННЫХ===")
scaler = MinMaxScaler()

#Нормализуем числовые столбцы
numeric_to_scale = [col for col in numeric_columns if col not in ['PassengerId', 'Survived']]
df[numeric_to_scale] = scaler.fit_transform(df[numeric_to_scale])

print("Данные после нормализации:")
print(df.head())

#Преобразование категориальных данных
print("===ПРЕОБРАЗОВАНИЕ КАТЕГОРИАЛЬНЫХ ДАННЫХ ===")
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)

print("Данные после преобразования:")
print(df.head())

#Сохранение обработанных данных
print("===СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ===")
df.to_csv("processed_titanic.csv", index=False)
print("Обработанные данные сохранены в 'processed_titanic.csv'")

print("Практическое задание завершено!")