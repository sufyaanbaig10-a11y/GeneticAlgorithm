import time
import numba
import Reporter
import numpy as np
import math
from numba import jit, prange

numba.set_num_threads(2)

@jit()
def contains(arr, value):
    """ Checks whether a value is present inside the given array"""
    for i in arr:
        if i == value:
            return True
    return False

@jit()
def fitness(ind, distanceMatrix):
    """Objective function of the TSP, contains the #infinities and the total distance of the tour (w/o the infinities)

    :param ind: The individual whose fitness score is calculated
    :param distanceMatrix: Asymmetric matrix whose (i,j) element contains the length of the vertex from city i to city j, can be np.inf
    :return: A 2D-array containing the number of infinities and the total distance of the tour
    """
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

    return np.array((distance, infinities))

@jit()
def fitnessPop(population, distanceMatrix):
    fitVals = np.zeros(population.shape[0])

    for idx in range(population.shape[0]):
        fitVals[idx] = fitness(population[idx], distanceMatrix)[0]

    return fitVals

# @jit()
# def initGreedy(popNum, distanceMatrix):
#     """ Initialization algorithm using a greedy step to introduce some "high quality individuals"
#
#     Creates: population
#
#     :param popNum: The number of individuals created using a greedy step
#     :param distanceMatrix: Used to calculate the greedy step for all tours
#     :return: Returns a population of individuals created by a greedy algorithm
#     """
#
#     # np.random.seed(seed=0)
#     numCities = distanceMatrix.shape[0]
#     population = np.empty(shape=(popNum, numCities), dtype=np.uint16)
#     for idx in range(population.shape[0]):
#         for idxTour in range(numCities):
#             if idxTour == 0:
#                 population[idx, idxTour] = np.random.randint(low=0, high=numCities)
#             else:
#                 verticesArr = distanceMatrix[population[idx, idxTour-1], :]
#                 idxSortedVertices = np.argsort(verticesArr)
#
#                 for city in idxSortedVertices:
#                     if not contains(population[idx, :idxTour], city):
#                         population[idx, idxTour] = city
#                         break
#
#     # normalize generated tours/individuals, by rolling them such that city 0 is at index 0
#     for tour in population:
#         if tour[0] != 0:
#
#             idxZero = 0
#             for city in tour:
#                 if city == 0:
#                     break
#                 idxZero += 1
#
#             tour = np.roll(tour, -idxZero)
#
#     return population

@jit(parallel=True)
def nestedLSO(population, fitVals, numNeighbors, distanceMatrix):
    """ This is the Local Search Operator for the genetic algorithm that performs.
    A neighborhood of an individual is defined as all the possible individuals one
    can get from a single swap performed on that individual.

    Mutates: population, fitVals

    :param population: The chosen ones on whom the LSO is performed on
    :param distanceMatrix: Used to calculate the fitness when performing the LS
    :return: Returns the locally optimized individuals
    """
    # np.random.seed(seed=0)

    for idxInd in prange(population.shape[0]):
        best = population[idxInd]
        localOptimum = fitness(best, distanceMatrix)
        for idx1 in range(numNeighbors):
            a = np.random.randint(1, population.shape[1])
            b = np.random.randint(1, population.shape[1])

            while a == b:
                b = np.random.randint(1, population.shape[1])

            neighbor = population[idxInd].copy()
            neighbor[a], neighbor[b] = neighbor[b], neighbor[a]

            newFitVal = fitness(neighbor, distanceMatrix)
            if newFitVal[1] < localOptimum[1]:
                best = neighbor.copy()
                localOptimum = newFitVal
            elif newFitVal[1] == localOptimum[1] and newFitVal[0] < localOptimum[0]:
                best = neighbor.copy()
                localOptimum = newFitVal

            for idx2 in range(numNeighbors):
                c = np.random.randint(1, population.shape[1])
                d = np.random.randint(1, population.shape[1])

                while c == d:
                    d = np.random.randint(1, population.shape[1])

                neighbor2 = neighbor.copy()
                neighbor2[c], neighbor2[d] = neighbor2[d], neighbor2[c]

                newFitVal2 = fitness(neighbor2, distanceMatrix)
                if newFitVal2[1] < localOptimum[1]:
                    best = neighbor2.copy()
                    localOptimum = newFitVal2
                elif newFitVal2[1] == localOptimum[1] and newFitVal2[0] < localOptimum[0]:
                    best = neighbor2.copy()
                    localOptimum = newFitVal2
        population[idxInd] = best
        fitVals[idxInd] = localOptimum
    return None

@jit()
def LSO(population, fitVals, numNeighbors, distanceMatrix):
    for idxInd in range(population.shape[0]):
        best = population[idxInd].copy()
        localOptimum = fitness(best, distanceMatrix)
        for idx1 in range(numNeighbors):
            a = np.random.randint(1, population.shape[1])
            b = np.random.randint(1, population.shape[1])

            while a == b:
                b = np.random.randint(1, population.shape[1])

            neighbor = population[idxInd].copy()
            neighbor[a], neighbor[b] = neighbor[b], neighbor[a]

            newFitVal = fitness(neighbor, distanceMatrix)
            if newFitVal[1] < localOptimum[1]:
                best = neighbor.copy()
                localOptimum = newFitVal
            elif newFitVal[1] == localOptimum[1] and newFitVal[0] < localOptimum[0]:
                best = neighbor.copy()
                localOptimum = newFitVal
        population[idxInd] = best
        fitVals[idxInd] = localOptimum

    return None

@jit()
def inversionLSO(population, fitVals, numNeighbors, distanceMatrix):
    for idxInd in range(population.shape[0]):
        best = population[idxInd].copy()
        localOptimum = fitness(best, distanceMatrix)
        for idx1 in range(numNeighbors):
            a = np.random.randint(1, population.shape[1])
            b = np.random.randint(1, population.shape[1])

            while a == b:
                b = np.random.randint(1, population.shape[1])

            if a>b:
                dummy = a
                a = b
                b = dummy

            neighbor = population[idxInd].copy()
            # neighbor[a:b+1] = neighbor[a:b+1][::-1]
            # Code snippet below does this explicitly
            left = a
            right = b

            while left < right:
                temp = neighbor[left]
                neighbor[left] = neighbor[right]
                neighbor[right] = temp

                left += 1
                right -= 1

            newFitVal = fitness(neighbor, distanceMatrix)
            if newFitVal[1] < localOptimum[1]:
                best = neighbor.copy()
                localOptimum = newFitVal
            elif newFitVal[1] == localOptimum[1] and newFitVal[0] < localOptimum[0]:
                best = neighbor.copy()
                localOptimum = newFitVal
        population[idxInd] = best
        fitVals[idxInd] = localOptimum

    return None

# @jit()
# def initialization(totPopNum, pGreedy, distanceMatrix):
#     """Initializes the population using the given proportions of pGreedy and pRandom.
#        !!Care should be taken such that pGreedy and pRandom give whole numbers when multiplied to popNum!!"""
#
#     population = np.empty(shape=(totPopNum, distanceMatrix.shape[0]), dtype=np.uint16)
#
#     numPopGreedy = int(pGreedy*totPopNum)
#     numPopRandom = totPopNum - numPopGreedy
#
#     population[:numPopGreedy] = initGreedy(numPopGreedy, distanceMatrix)
#     population[numPopGreedy:] = initRandom(numPopRandom, distanceMatrix.shape[0])
#
#     return population

def selection(population, kTournament, distanceMatrix):
    """ Selection operator that uses k-Tournament to choose the parents from the population.
        In total there are #self.pop, k-Tournaments held

    Creates: Parents | 2D-array containing the individuals selected for procreation

    Invariants: population, kTournament, distanceMatrix

    :param population: contains population PRE MUTATION
    :param kTournament: determines the number of participants in each tournament that is held to choose a parent
    :param distanceMatrix: the (i,j) value contains the length of the vertex going from city i to city j
    :return: The selected parents (can contain duplicates) that are used to create the offspring
    """
    # np.random.seed(seed=0)
    numParents = population.shape[0]
    parents = np.empty((numParents, population.shape[1]), dtype=np.uint16)
    fitVals = np.zeros((population.shape[0], 2))
    for idx in range(population.shape[0]):
        fitVals[idx] = fitness(population[idx], distanceMatrix)

    for k in range(numParents):
        tournament = np.random.randint(0, population.shape[0], size=kTournament)

        idxWinner = tournament[0]
        for i in tournament[1:]:
            if fitVals[idxWinner][1] > fitVals[i][1]:
                idxWinner = i
            elif fitVals[idxWinner][1] == fitVals[i][1]:
                if fitVals[idxWinner][0] > fitVals[i][0]:
                    idxWinner = i

        parents[k] = population[idxWinner]

    return parents, fitVals


def recomb1(population, parents, numOffspring):
    """ Recombination method, it is based on Order Crossover, see book

    Invariants: population, parents

    Creates: Offspring

    :param population:
    :param parents:
    :return: Returns a concatenated 2D-array using np.concatenate(population, offspring) which contains
             the population and its offspring
    """

    #np.random.seed(seed=0)
    order = np.arange(parents.shape[0])
    np.random.shuffle(order)

    offspring = np.empty(shape=(numOffspring, parents.shape[1]), dtype=np.uint16)

    for idx in range(0, order.shape[0], 2):
        p1 = parents[order[idx]]
        p2 = parents[order[idx + 1]]

        offspring[idx] = orderCrossover(p1, p2)
        offspring[idx + 1] = orderCrossover(p2, p1)

    return np.concatenate((population, offspring))


def orderCrossover(p1, p2):
    """
    Helper function of recomb1, performs the Order Crossover with only one crossover index chosen at random

    Invariants: p1, p2

    Creates: child which is a new individual containing the genetic material of p1 and p2

    :param p1: Parent 1
    :param p2: Parent 2
    :return: Returns a child created using the Order Crossover Operator on p1 and p2
    """

    child = np.empty(p1.shape[0], dtype=np.uint16)
    crossover = np.random.randint(low=1, high=p1.shape[0])

    citiesInserted = np.zeros(shape=p1.shape[0], dtype=np.bool_)

    child[:crossover] = p1[:crossover]
    citiesInserted[p1[:crossover]] = True

    p2 = np.roll(p2, -crossover)

    idxChild = 0
    for city in p2:
        if not citiesInserted[city]:
            child[crossover + idxChild] = city
            idxChild += 1

    return child


def mutation(population, mutProb, fitVals, distanceMatrix):
    """ Performs mutation to the population (excluding the best individual) where chance of mutating an individual equals mutProb.
        Has a diversity promotion function as well when (meanPop - bestFitVal)/meanPop < convergenceLimit:
            1. Kicks up the mutation probability
            2. Introduces the shuffle mutation operator, preserving the normalization

    Mutates: (population)

    Creates: (totFitVals)

    Invariant: (distanceMatrix, mutProb) """

    fitValsOffspring = np.empty(shape=(population.shape[0] - fitVals.shape[0], 2))
    for idx in range(fitValsOffspring.shape[0]):
        fitValsOffspring[idx] = fitness(population[idx+fitVals.shape[0]], distanceMatrix)

    fitVals = np.concatenate((fitVals, fitValsOffspring))

    # np.random.seed(seed=0)
    popMean = np.mean(fitVals[:, 0])
    fitInf = fitVals[:, 1]
    idxSortInfs = np.argsort(fitInf)

    # set of all individuals with the lowest amount of infinities
    idxShortestPath = 0
    for idx in idxSortInfs:
        if fitInf[idx] != fitInf[idxSortInfs[0]]:
            break
        idxShortestPath += 1

    fitDist = fitVals[idxSortInfs[:idxShortestPath], 0]
    idxSortDist = np.argsort(fitDist)

    bestFitVal = fitDist[idxSortDist[0]]
    bestIndIdx = idxSortInfs[idxSortDist[0]]

    if (popMean - bestFitVal) / popMean < 0.015:
        mutProb = 0.80

    idx = 0
    for ind in population:
        randVar = np.random.random()
        if randVar <= mutProb and idx != bestIndIdx:
            a, b = np.random.randint(low=1, high=population.shape[1], size=2)
            if a > b:
                a, b = b, a
            ind[a:b + 1] = ind[a:b + 1][::-1]

            if randVar < mutProb / 10 and idx != bestIndIdx:
                np.random.shuffle(ind[1:])

            fitVals[idx] = fitness(ind, distanceMatrix)

            if fitVals[idx][1] < fitVals[bestIndIdx][1]:
                bestFitVal = fitVals[idx][0]
                bestIndIdx = idx
            elif fitVals[idx][1] == fitVals[bestIndIdx][1]:
                if fitVals[idx][0] < bestFitVal:
                    bestFitVal = fitVals[idx][0]
                    bestIndIdx = idx
        idx += 1
    return fitVals, bestIndIdx


def elimination2(population, kTournament, fitVals, popNum, idxElite):
    """ Performs k-Tournament WITHOUT replacement with elitism to guarantee survival of the best individual"""

    survivors = np.empty(
        (popNum, population.shape[1]),
        dtype=np.uint16
    )

    idxSurvivors = np.empty(popNum, dtype=np.int64)

    survivors[0] = population[idxElite]
    idxSurvivors[0] = idxElite

    for k in range(1, popNum):
        while True:
            tournament = np.random.randint(
                0,
                population.shape[0],
                size=kTournament
            )
            idxWinner = tournament[0]

            for i in tournament[1:]:
                if fitVals[idxWinner, 1] > fitVals[i, 1]:
                    idxWinner = i
                elif fitVals[idxWinner, 1] == fitVals[i, 1]:
                    if fitVals[idxWinner, 0] > fitVals[i, 0]:
                        idxWinner = i

            # Check whether winner has already survived
            if not contains(idxSurvivors[:k], idxWinner):
                break

        idxSurvivors[k] = idxWinner
        survivors[k] = population[idxWinner]

    return survivors, fitVals[idxSurvivors]

class r0948769:
    """ Class that contains the method optimize() containing the genetic algorithm.
        It uses the class Reporter to report and log statistics of each run to a .csv file
        After a hard constraint of 300seconds, the genetic algorithm is forced to stop"""

    def __init__(self, popNum=1, mutProb=0.5, kTournament=3, genLimit=100, numNeighbors=20):
        self.reporter = Reporter.Reporter(self.__class__.__name__)

        self.popNum = popNum # this is later multiplied by sqrt(N), where N is total number of cities
        self.numOffspring = 1 # this is later multiplied by self.popNum
        self.pGreedy = 0.0 # pRandom is calculated using the constraint pGreedy + pRandom = 1

        self.mutProb = mutProb
        self.kTournament = kTournament
        self.numNeighbors = numNeighbors

        self.genLimit = genLimit

    def optimize(self, filename):
        """ This function contains the whole genetic algorithm and also calls on Reporter to log
        the statistics of every run in a .csv file
        """
        # Read distance matrix from file.
        file = open(filename)
        distanceMatrix = np.loadtxt(file, delimiter=",")
        file.close()

        numCities = distanceMatrix.shape[0]

        self.popNum *= math.isqrt(numCities)
        if (self.popNum % 2) != 0:
            self.popNum += 1

        self.numOffspring = self.popNum

        rng = np.random.default_rng()

        def initRandom():
            """Generates a random population for the TSP containing #popNum of individuals

            Invariants: popNum, numCities

            Creates: Population, which is randomly created and is utilized to kickstart the EA

            :param popNum: The number of individual in the randomly created population
            :param numCities: The number of cities in our TSP
            :return: Returns a random 2D-array containing random individuals for the TSP
            """
            # np.random.seed(seed=0)
            population = np.empty((self.popNum, numCities), dtype=np.uint16)

            arr = np.arange(numCities, dtype=np.uint16)
            tail = arr[1:]

            for i in range(self.popNum):
                np.random.shuffle(tail)
                population[i] = arr
            return population

        def elimination(population, totFitVals):
            """ Performs elimination by choosing the top self.pop fitness based individuals

            Invariants: population, fitVals

            Creates: totFitVals[survivors] | which contains the fitnessvalues of the survivors

            :param population: 2D-array containing mutated population and offspring
            :param fitVals: These are the fitness values of the population, EXCLUDING the offspring and AFTER mutation operator
            :return: Returns the surviving individuals based on the fitness function and also their fitness values
            """

            idxSorted = np.lexsort((totFitVals[:, 0], totFitVals[:, 1]))

            return population[idxSorted[:self.popNum]], totFitVals[idxSorted[:self.popNum]]

        t0 = time.time()
        population = initRandom()
        t00 = time.time()
        print('Init compile- and run-time: ', t00-t0)

        generation = 0
        loadingVar = -1

        timeArrSel = 0.0
        timeArrRecomb = 0.0
        timeArrMut = 0.0
        timeArrLSO = 0.0
        timeArrInvLSO = 0.0
        timeArrElim = 0.0

        while generation < self.genLimit:

            # MAIN LOOP
            t0 = time.time()
            parents, fitVals = selection(population, self.kTournament, distanceMatrix)
            timeArrSel += time.time()-t0
            print('First Selection call: ', time.time()-t0)

            t0 = time.time()
            popAndOff = recomb1(population, parents, self.numOffspring)
            timeArrRecomb += time.time() - t0
            print('First Recombination call: ', time.time() - t0)

            t0 = time.time()
            fitVals, idxElite = mutation(popAndOff, self.mutProb, fitVals, distanceMatrix)
            timeArrMut += time.time() - t0
            print('First Mutation call: ', time.time() - t0)


            # timeTest1[generation] = t22 - t11

            # LSO can change idxElite, code does not take this into account
            if True:
                t0 = time.time()

                inversionLSO(popAndOff, fitVals, self.numNeighbors, distanceMatrix)

                timeArrInvLSO += time.time() - t0
                print('First Inversion LSO call: ', time.time() - t0)
            else:
                t0 = time.time()

                LSO(popAndOff, fitVals, self.numNeighbors, distanceMatrix)

                timeArrLSO += time.time() - t0
                print('First LSO call: ', time.time() - t0)

            t0 = time.time()
            population, fitVals = elimination2(popAndOff, self.kTournament, fitVals, self.popNum, idxElite)
            timeArrElim += time.time() - t0
            print('First Elimination call: ', time.time() - t0)

            idxSorted = np.lexsort((fitVals[:, 0], fitVals[:, 1]))

            meanObjective = np.mean(fitVals[:, 0])

            if fitVals[idxSorted[0]][1] < 1:
                bestObjective = fitVals[idxSorted[0]][0]
            else:
                bestObjective = -1

            bestSolution = population[idxSorted[0]]

            generation += 1

            #Loading Screen
            if loadingVar != (generation * 100)//self.genLimit:
                loadingVar = (generation * 100)//self.genLimit
                print(loadingVar, "%", "\n",
                      "Iteration: ", generation, "\n",
                      "Mean value: ", meanObjective, "\n",
                      "Best Value: ", bestObjective)

            # Call the reporter with:
            #  - the mean objective function value of the population
            #  - the best objective function value of the population
            #  - a 1D NumPy array in the cycle notation containing the best solution
            #    with city numbering starting from 0
            # Leave the next three lines as they are.
            timeLeft = self.reporter.report(meanObjective, bestObjective, bestSolution)

            if timeLeft < 0.5:
                print('BREAK TRIGGERED DUE TO TIME LIMIT BREACHED')
                break

        # print('Mean runtime LSO: ', np.mean(timeTest))
        # print('Mean runtime variation operators: ', np.mean(timeTest1))
        # Your code here.

        return bestObjective

__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"
if __name__ == '__main__':
    solver = r0948769(popNum=2, mutProb=0.35, kTournament=3, genLimit=50, numNeighbors=500)

    t0 = time.time()
    print(solver.optimize("tour250.csv"))

    t1 = time.time()
    print(t1-t0)