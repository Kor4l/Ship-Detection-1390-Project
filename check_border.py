import numpy as np
import pipeline as P

data_path = r"C:\Users\16585\Desktop\archive\shipsnet\shipsnet"

X, y, names = P.load_dataset(data_path)

tr, va, te = P.stratified_split(y, seed=0)

print("Extracting training features...")

Ftr = P.extract_all(X[tr], P.DEFAULT_PARAMS)

sides = Ftr["sides"][y[tr] == 1]

print("\nBorder Analysis")
print("-----------------------------")

for k in range(5):
    count = np.sum(sides == k)
    print("Blob touches", k, "sides:", count)

n_touch = np.sum(sides > 0)

print("-----------------------------")
print("Total training ship images:", len(sides))
print("Images touching borders:", n_touch)
print("Percentage:", n_touch / len(sides) * 100)