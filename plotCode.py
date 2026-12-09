import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv("r0948769.csv", header=1, usecols=[0, 1, 2, 3],
    names=["Iteration", "Elapsed time", "Mean value", "Best value"])

df.columns = df.columns.str.strip().str.lstrip("# ")

# Verify cleaned names: ['Iteration', 'Elapsed time', 'Mean value', 'Best value', 'Cycle']
print(df.columns)

plt.figure(figsize=(8, 5))
plt.plot(df["Iteration"], df["Mean value"], label="Mean value", marker='o')
plt.plot(df["Iteration"], df["Best value"], label="Best value", marker='p')

plt.xlabel("Iteration")
plt.ylabel("Value")
plt.title("Optimization Progress")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()