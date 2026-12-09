import Reporter
import numpy as np
import math
from numba import jit

@jit()
def fitness(ind, distanceMatrix):
	if distanceMatrix[ind[-1], ind[0]] != np.inf:
		distance = distanceMatrix[ind[-1], ind[0]]
		infinities = 0
	else:
		distance = 0.0
		infinities = 1

	for idx in range(ind.shape[0] - 1):
		step = distanceMatrix[ind[idx], ind[idx + 1]]
		if step != np.inf:
			distance += step
		else:
			infinities += 1

	return np.array([distance, infinities])

@jit()
def fitnessPop(population, distanceMatrix):
	fitVals = np.zeros((population.shape[0], 2))

	for idx in range(population.shape[0]):
		fitVals[idx] = fitness(population[idx], distanceMatrix)

	return fitVals

@jit()
def initialization(popNum, numCities):
	np.random.seed(0)
	population = np.empty((popNum, numCities), dtype=np.uint16)

	arr = np.arange(numCities, dtype=np.uint16)
	tail = arr[1:]

	for i in range(popNum):
		np.random.shuffle(tail)
		population[i] = arr
	return population

class r0948769:

	def __init__(self):
		self.reporter = Reporter.Reporter(self.__class__.__name__)
		self.popNum = 10 # this is later multiplied by sqrt(N), where N is total number of cities
		self.mutProb = 0.2
		self.kTournament = 3
		self.genLimit = 100

	def optimize(self, filename):
		# Read distance matrix from file.
		file = open(filename)
		distanceMatrix = np.loadtxt(file, delimiter=",")
		file.close()

		numCities = distanceMatrix.shape[0]
		self.popNum = math.isqrt(numCities)
		if (self.popNum % 2) != 0:
			self.popNum += 1

		rng = np.random.default_rng(seed=0)

		def selection(population):
			numParents = population.shape[0]
			parents = np.empty((numParents, population.shape[1]), dtype=np.uint16)
			fitVals = np.zeros((self.popNum, 2))
			for idx in range(population.shape[0]):
				fitVals[idx] = fitness(population[idx], distanceMatrix)

			for i in range(numParents):
				tournament = rng.integers(0, population.shape[0], size = self.kTournament)

				idxSorted = np.lexsort((fitVals[tournament][:,0], fitVals[tournament][:,1]))
				parents[i] = population[tournament[idxSorted[0]]]

			return parents

		def recomb1(population, parents):
			order = np.arange(parents.shape[0])
			rng.shuffle(order)

			offspring = np.empty((parents.shape[0], parents.shape[1]), dtype=np.uint16)

			for idx in range(0, order.shape[0], 2):
				p1 = parents[order[idx]]
				p2 = parents[order[idx+1]]

				offspring[idx] = orderCrossover(p1, p2)
				offspring[idx+1] = orderCrossover(p2, p1)

			return np.concat((population, offspring))

		def orderCrossover(p1, p2):
			child = np.zeros(p1.shape[0], dtype = np.uint16)

			crossover = rng.integers(low=1, high=numCities)

			child[:crossover] = p1[:crossover]

			isIn = np.isin(p2[crossover:], child, assume_unique=True)

			idxChild = 0
			for i in range(p2[crossover:].shape[0]):
				if not (isIn[i]):
					child[crossover+idxChild] = p2[crossover+i]
					idxChild += 1

			if idxChild != p2[crossover:].shape[0]:
				leftOver = np.isin(p2[:crossover], child, assume_unique=True)
				for i in range(leftOver.shape[0]):
					if not leftOver[i]:
						child[crossover+idxChild] = p2[:crossover][i]
						idxChild += 1

			return child

		def mutation(population):
			for ind in population:
				randVar1 = rng.random()
				if randVar1 <= self.mutProb:
					a, b = rng.integers(low=1, high=population.shape[1], size=2)
					if a > b:
						a, b = b, a
					ind[a:b+1] = ind[a:b+1][::-1]

			return None

		def elimination(population):
			numPop = population.shape[0]
			fitnessValues = np.empty((numPop, 2))

			for idx in range(numPop):
				fitnessValues[idx] = fitness(population[idx], distanceMatrix)

			idxSorted = np.lexsort((fitnessValues[:, 0], fitnessValues[:, 1]))

			return population[idxSorted[:self.popNum]]

		population = initialization(self.popNum, numCities)
		yourConvergenceTestsHere = True
		generation = 1
		while (yourConvergenceTestsHere):
			# Your code here.

			if generation == self.genLimit:
				yourConvergenceTestsHere = False

			parents = selection(population)
			popAndOff = recomb1(population, parents)
			mutation(popAndOff)
			population = elimination(popAndOff)

			fitVals = fitnessPop(population, distanceMatrix)[0]
			idxSorted = np.argsort(fitVals)

			meanObjective = np.mean(fitVals)
			bestObjective = fitVals[idxSorted[0]]
			bestSolution = population[idxSorted[0]]

			generation += 1


			# Call the reporter with:
			#  - the mean objective function value of the population
			#  - the best objective function value of the population
			#  - a 1D NumPy array in the cycle notation containing the best solution
			#    with city numbering starting from 0
			# Leave the next three lines as they are.
			timeLeft = self.reporter.report(meanObjective, bestObjective, bestSolution)
			if timeLeft < 0:
				break

		# Your code here.
		return bestObjective, bestSolution

__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"
if __name__ == '__main__':
	solver = r0948769()
	solver.optimize("tour50.csv")