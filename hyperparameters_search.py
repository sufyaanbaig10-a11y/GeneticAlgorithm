import basicAlgo
import numpy as np
import matplotlib.pyplot as plt

def run(samplesize, stepMut, stepPop):

    mutProbArr = np.arange(0.01, 0.016, stepMut)
    popNumArr = np.arange(110, 120, stepPop)

    mutVals, popVals = np.meshgrid(mutProbArr, popNumArr)

    results = np.empty(shape=(mutProbArr.shape[0], popNumArr.shape[0]))

    idx1 = 0
    for mutProb in mutProbArr:
        idx2 = 0
        for popNum in popNumArr:
            sample = np.empty(samplesize)
            for i in range(samplesize):
                solver = basicAlgo.r0948769(popNum=popNum, mutProb=0.15, kTournament=3, genLimit=100, convergenceLimit=mutProb)
                sample[i] = solver.optimize("tour50.csv")

            results[idx1, idx2] = np.mean(sample)

            print(idx1, idx2, end="  ")
            idx2 += 1
        idx1 += 1


    return mutProbArr, popNumArr, results


samplesize=10
stepMut=0.002
stepPop=10

mutArr, popArr, res = run(samplesize, stepMut, stepPop)
print(res)

plt.pcolormesh(popArr, mutArr, res, cmap="viridis", shading="nearest")
plt.title("Hyperparamenter search using 100 iterations, samplesize = 5, 3-Tournament")
plt.xlabel("self.popNum")
plt.ylabel("Mutation Probability")
plt.colorbar(label="Fitness Value")
plt.show()