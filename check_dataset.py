import numpy as np
import pipeline as P

data_path = r"C:\Users\16585\Desktop\archive\shipsnet\shipsnet"

X, y, names = P.load_dataset(data_path)

print("Dataset Information")
print("-----------------------------")
print("Total images:", len(X))
print("Image shape:", X[0].shape)
print("Ship images:", np.sum(y == 1))
print("No Ship images:", np.sum(y == 0))
print("Ship percentage:", np.mean(y == 1) * 100)
print("No Ship percentage:", np.mean(y == 0) * 100)

tr, va, te = P.stratified_split(y, seed=0)

print("\nDataset Split")
print("-----------------------------")

for name, idx in [("Training", tr), ("Validation", va), ("Testing", te)]:
    print(name)
    print("Total:", len(idx))
    print("Ship:", np.sum(y[idx] == 1))
    print("No Ship:", np.sum(y[idx] == 0))
    print("Percentage:", len(idx) / len(y) * 100)
    print("-----------------------------")