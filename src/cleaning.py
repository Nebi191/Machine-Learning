import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/adult.csv')

df = df.replace('?', np.nan)

columns_with_nan = ['workclass', 'occupation', 'native-country']

for col in columns_with_nan:
    col_mode = df[col].mode()[0]

    df[col] = df[col].fillna(col_mode)

df.columns = [col.replace('-', '_') for col in df.columns]

df.to_csv('data/adult_cleaned.csv', index=False)