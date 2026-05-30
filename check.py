import pandas as pd
print("Training Data")
df = pd.read_csv(r'Data\exoTrain.csv')
print(df['LABEL'].value_counts())

print("\nTesting Data")
df = pd.read_csv(r'Data\exoTest.csv')
print(df['LABEL'].value_counts())