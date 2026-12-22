import time
import numba
import Reporter
import numpy as np
from numba import njit, prange
import matplotlib.pyplot as plt
np.set_printoptions(threshold=np.inf)
numba.set_num_threads(2)

@njit()
def containsArr(arrs, arr):
    counter = 0
    for idx1 in range(arrs.shape[0]):
        for idx2 in range(arrs.shape[1]):
            if arr[idx2] != arrs[idx1][idx2]:
                counter += 1
                break
    if counter == arrs.shape[0]:
        return False
    return True

@njit()
def contains(arr, value):
    """ Checks whether a value, either a number or a numpy array is present inside the given array"""
    for i in arr:
        if i == value:
            return True
    return False

@njit()
def fitness(ind, distanceMatrix):
    """Objective function of the TSP, contains the #infinities and the total distance of the tour (w/o the infinities)

    :param ind: The individual whose fitness score is calculated
    :param distanceMatrix: Asymmetric matrix whose (i,j) element contains the length of the vertex from city i to city j, can be np.inf
    :return: A 2D-array containing the number of infinities and the total distance of the tour
    """
    fitVal = np.empty(shape=(2))
    if distanceMatrix[ind[-1], ind[0]] != np.inf:
        fitVal[0] = distanceMatrix[ind[-1], ind[0]]
        fitVal[1] = 0
    else:
        fitVal[0] = 0.0
        fitVal[1] = 1

    for idx in range(ind.shape[0] - 1):
        step = distanceMatrix[ind[idx], ind[idx + 1]]
        if step != np.inf:
            fitVal[0] += step
        else:
            fitVal[1] += 1

    return fitVal

@njit()
def fitnessPop(population, distanceMatrix):
    fitVals = np.zeros((population.shape[0], 2))
    for idx in range(population.shape[0]):
        fitVals[idx] = fitness(population[idx], distanceMatrix)
    return fitVals

@njit()
def distance(ind1, ind2):
    vertArr1 = np.empty(shape=(ind1.shape[0]), dtype=np.uint16)
    lenTour = ind1.shape[0]

    dist = 0

    vertArr1[ind1[-1]] = ind1[0]

    for idx in range(lenTour - 1):
        vertArr1[ind1[idx]] = ind1[idx+1]

    for idx in range(lenTour):
        if vertArr1[ind2[idx]] != ind2[(idx+1)%lenTour]:
            dist += 1
    return dist


@njit()
def injectLSOIndividuals(population, fitVals, distanceMatrix, numIndividualGenerated, numNeighbors, invLSO, kTournament, pReplace=0.30):
    popNum, numCities = population.shape

    # Generate random individuals
    newPopulation = initRandom(numIndividualGenerated, numCities)
    newFitVals = fitnessPop(newPopulation, distanceMatrix)

    # Apply local search to all generated individuals
    if invLSO:
        inversionLSO(
            newPopulation,
            newFitVals,
            numNeighbors,
            distanceMatrix,
            numIndividualGenerated,
            kTournament
        )
    else:
        LSO(
            newPopulation,
            newFitVals,
            numNeighbors,
            distanceMatrix,
            numIndividualGenerated,
            kTournament
        )

    # Determine number of replacements
    numReplace = min(
        numIndividualGenerated,
        int(popNum * pReplace)
    )

    # Track which individuals have already been selected
    selectedNew = np.zeros(numIndividualGenerated, dtype=np.bool_)
    selectedOld = np.zeros(popNum, dtype=np.bool_)

    for i in range(numReplace):

        # Find best unused generated individual
        idxBest = -1

        for j in range(numIndividualGenerated):
            if selectedNew[j]:
                continue

            if idxBest == -1:
                idxBest = j
            elif newFitVals[j, 1] < newFitVals[idxBest, 1]:
                idxBest = j
            elif newFitVals[j, 1] == newFitVals[idxBest, 1]:
                if newFitVals[j, 0] < newFitVals[idxBest, 0]:
                    idxBest = j

        # Find worst unused existing individual
        idxWorst = -1

        for j in range(popNum):
            if selectedOld[j]:
                continue

            if idxWorst == -1:
                idxWorst = j
            elif fitVals[j, 1] > fitVals[idxWorst, 1]:
                idxWorst = j
            elif fitVals[j, 1] == fitVals[idxWorst, 1]:
                if fitVals[j, 0] > fitVals[idxWorst, 0]:
                    idxWorst = j

        # Replace individual and dxWorst] = newPopulation[idxBest]
        fitVals[idxWorst] = newFitVals[idxBest]

        selectedNew[idxBest] = True
        selectedOld[idxWorst] = True

    return None

@njit()
def initRandom(popNum, numCities):
    """Generates a random population for the TSP containing #popNum of individuals

    Invariants: popNum, numCities

    Creates: Population, which is randomly created and is utilized to kickstart the EA

    :param popNum: The number of individual in the randomly created population
    :param numCities: The number of cities in our TSP
    :return: Returns a random 2D-array containing random individuals for the TSP
    """
    # np.random.seed(seed=0)
    population = np.empty((popNum, numCities), dtype=np.uint16)

    arr = np.arange(numCities, dtype=np.uint16)
    tail = arr[1:]

    for i in range(popNum):
        np.random.shuffle(tail)
        population[i] = arr
    return population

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
#                 verticesArr = distanceMatrix[population[idx, idxTour - 1], :]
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
#############################################
# @njit(parallel=True)
# def nestedLSO(population, fitVals, numNeighbors, distanceMatrix):
#     """ This is the Local Search Operator for the genetic algorithm that performs.
#     A neighborhood of an individual is defined as all the possible individuals one
#     can get from a single swap performed on that individual.
#
#     Mutates: population, fitVals
#
#     :param population: The chosen ones on whom the LSO is performed on
#     :param distanceMatrix: Used to calculate the fitness when performing the LS
#     :return: Returns the locally optimized individuals
#     """
#     # np.random.seed(seed=0)
#
#     for idxInd in prange(population.shape[0]):
#         best = population[idxInd]
#         localOptimum = fitness(best, distanceMatrix)
#         for idx1 in range(numNeighbors):
#             a = np.random.randint(1, population.shape[1])
#             b = np.random.randint(1, population.shape[1])
#
#             while a == b:
#                 b = np.random.randint(1, population.shape[1])
#
#             neighbor = population[idxInd].copy()
#             neighbor[a], neighbor[b] = neighbor[b], neighbor[a]
#
#             newFitVal = fitness(neighbor, distanceMatrix)
#             if newFitVal[1] < localOptimum[1]:
#                 best = neighbor.copy()
#                 localOptimum = newFitVal
#             elif newFitVal[1] == localOptimum[1] and newFitVal[0] < localOptimum[0]:
#                 best = neighbor.copy()
#                 localOptimum = newFitVal
#
#             for idx2 in range(numNeighbors):
#                 c = np.random.randint(1, population.shape[1])
#                 d = np.random.randint(1, population.shape[1])
#
#                 while c == d:
#                     d = np.random.randint(1, population.shape[1])
#
#                 neighbor2 = neighbor.copy()
#                 neighbor2[c], neighbor2[d] = neighbor2[d], neighbor2[c]
#
#                 newFitVal2 = fitness(neighbor2, distanceMatrix)
#                 if newFitVal2[1] < localOptimum[1]:
#                     best = neighbor2.copy()
#                     localOptimum = newFitVal2
#                 elif newFitVal2[1] == localOptimum[1] and newFitVal2[0] < localOptimum[0]:
#                     best = neighbor2.copy()
#                     localOptimum = newFitVal2
#         population[idxInd] = best
#         fitVals[idxInd] = localOptimum
#     return None

@njit(parallel=True)
def LSO(population, fitVals, numNeighbors, distanceMatrix, numInd, kTournament):
    idxChosenInd = np.empty(shape=numInd, dtype=np.uint16)

    for k in range(numInd):
        while True:
            tournament = np.random.randint(0, population.shape[0], size=kTournament)
            idxWinner = tournament[0]

            for i in tournament[1:]:
                if fitVals[idxWinner, 1] > fitVals[i, 1]:
                    idxWinner = i
                elif fitVals[idxWinner, 1] == fitVals[i, 1]:
                    if fitVals[idxWinner, 0] > fitVals[i, 0]:
                        idxWinner = i

            # Check whether winner has already survived
            if not contains(idxChosenInd[:k], idxWinner):
                break
        idxChosenInd[k] = idxWinner

    for idx in prange(idxChosenInd.shape[0]):
        idxInd = idxChosenInd[idx]

        best = population[idxInd].copy()
        localOptimum = fitVals[idxInd]
        for idx1 in range(numNeighbors):
            left = np.random.randint(1, population.shape[1])
            right = np.random.randint(1, population.shape[1])

            while left == right:
                right = np.random.randint(1, population.shape[1])

            if left>right:
                left, right = right, left

            rollVar = np.random.randint(0, best.shape[0])
            neighbor = np.roll(best, rollVar)
            neighbor[left], neighbor[right] = neighbor[right], neighbor[left]

            newFitVal = fitness(neighbor, distanceMatrix)
            if newFitVal[1] < localOptimum[1]:
                if left!=rollVar and right!=rollVar:
                    best = np.roll(neighbor, -rollVar)
                else:
                    if left == rollVar:
                        best = np.roll(neighbor, -right)
                    else:
                        best = np.roll(neighbor, -left)
                localOptimum = newFitVal
            elif newFitVal[1] == localOptimum[1] and newFitVal[0] < localOptimum[0]:
                if left!=rollVar and right!=rollVar:
                    best = np.roll(neighbor, -rollVar)
                else:
                    if left == rollVar:
                        best = np.roll(neighbor, -right)
                    else:
                        best = np.roll(neighbor, -left)
                localOptimum = newFitVal

        population[idxInd] = best
        fitVals[idxInd] = localOptimum

    return population

@njit(parallel=True)
def inversionLSO(population, fitVals, numNeighbors, distanceMatrix, numInd, kTournament):
    idxChosenInd = np.empty(shape=numInd, dtype=np.uint16)

    for k in range(numInd):
        while True:
            tournament = np.random.randint(0, population.shape[0], size=kTournament)
            idxWinner = tournament[0]

            for i in tournament[1:]:
                if fitVals[idxWinner, 1] > fitVals[i, 1]:
                    idxWinner = i
                elif fitVals[idxWinner, 1] == fitVals[i, 1]:
                    if fitVals[idxWinner, 0] > fitVals[i, 0]:
                        idxWinner = i

            # Check whether winner has already survived
            if not contains(idxChosenInd[:k], idxWinner):
                break
        idxChosenInd[k] = idxWinner

    for idx in prange(idxChosenInd.shape[0]):

        idxInd = idxChosenInd[idx]

        best = population[idxInd].copy()
        localOptimum = fitVals[idxInd]
        for idx1 in range(numNeighbors):
            left = np.random.randint(1, population.shape[1])
            right = np.random.randint(1, population.shape[1])

            while left >= right:
                left = np.random.randint(1, population.shape[1])
                right = np.random.randint(1, population.shape[1])
            a = left
            b = right

            rollVar = np.random.randint(0, best.shape[0])

            neighbor = np.roll(best, rollVar)

            while left < right:
                temp = neighbor[left]
                neighbor[left] = neighbor[right]
                neighbor[right] = temp

                left += 1
                right -= 1

            newFitVal = fitness(neighbor, distanceMatrix)
            if newFitVal[1] < localOptimum[1]:
                if rollVar < a or rollVar > b:
                    best = np.roll(neighbor, -rollVar)
                else:
                    best = np.roll(neighbor, -(a+b-rollVar))
                localOptimum = newFitVal
            elif newFitVal[1] == localOptimum[1] and newFitVal[0] < localOptimum[0]:
                if rollVar < a or rollVar > b:
                    best = np.roll(neighbor, -rollVar)
                else:
                    best = np.roll(neighbor, -(a+b-rollVar))
                localOptimum = newFitVal
        population[idxInd] = best
        fitVals[idxInd] = localOptimum

    return None

@njit()
def selection(population, kTournament, fitVals):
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

    return parents

@njit()
def orderCrossover1(p1, p2):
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

@njit()
def orderCrossover2(p1, p2):
    """
    Helper function of recomb1, performs the Order Crossover with TWO crossover points chosen at random

    Invariants: p1, p2

    Creates: child which is a new individual containing the genetic material of p1 and p2

    :param p1: Parent 1
    :param p2: Parent 2
    :return: Returns a child created using the Order Crossover Operator on p1 and p2
    """

    child = np.empty(p1.shape[0], dtype=np.uint16)
    a = np.random.randint(low=1, high=p1.shape[0])
    b = np.random.randint(low=1, high=p1.shape[0])

    while a == b:
        b = np.random.randint(low=1, high=p1.shape[0])

    if a > b:
        a, b = b, a

    citiesInserted = np.zeros(shape=p1.shape[0], dtype=np.bool_)

    child[:b-a] = p1[a:b]
    citiesInserted[p1[a:b]] = True

    p2 = np.roll(p2, -b)

    idxChild = 0
    for city in p2:
        if not citiesInserted[city]:
            child[b-a + idxChild] = city
            idxChild += 1

    idxZero = 0
    for city in child:
        if city == 0:
            break
        idxZero += 1
    child = np.roll(child, -idxZero)

    return child

@njit()
def recomb1(population, parents, numOffspring):
    """ Recombination method, it is based on Order Crossover, see book

    Invariants: population, parents

    Creates: Offspring

    :param population:
    :param parents:
    :return: Returns a concatenated 2D-array using np.concatenate(population, offspring) which contains
             the population and its offspring
    """

    # np.random.seed(seed=0)
    order = np.arange(parents.shape[0])
    np.random.shuffle(order)

    offspring = np.empty(shape=(numOffspring, parents.shape[1]), dtype=np.uint16)

    for idx in range(0, order.shape[0], 2):
        p1 = parents[order[idx]]
        p2 = parents[order[idx + 1]]

        offspring[idx] = orderCrossover2(np.roll(p1, np.random.randint(0, p1.shape[0])), np.roll(p2, np.random.randint(0, p1.shape[0])))
        offspring[idx + 1] = orderCrossover2(np.roll(p2, np.random.randint(0, p2.shape[0])), np.roll(p1, np.random.randint(0, p1.shape[0])))

    return np.concatenate((population, offspring))

@njit()
def mutation(population, mutProb, fitVals, distanceMatrix):
    """ Performs mutation to the population (excluding the best individual) where chance of mutating an individual equals mutProb.
        Has a diversity promotion function as well when (meanPop - bestFitVal)/meanPop < convergenceLimit:
            1. Kicks up the mutation probability
            2. Introduces the shuffle mutation operator, preserving the normalization

    Mutates: (population)

    Creates: (totFitVals)

    Invariant: (distanceMatrix, mutProb) """
    totPop = population.shape[0]
    numParents = fitVals.shape[0]

    allFitVals = np.empty((totPop, 2), dtype=fitVals.dtype)
    allFitVals[:numParents] = fitVals

    for idx in range(totPop - numParents):
        allFitVals[idx + numParents] = fitness(population[idx + numParents], distanceMatrix)

    # Single-pass loop to replace np.mean and both np.argsort calls
    distSum = allFitVals[0, 0]
    bestFitVal = allFitVals[0, 0]
    bestInfs = allFitVals[0, 1]
    bestIndIdx = 0

    for idx in range(1, totPop):
        d = allFitVals[idx, 0]
        inf = allFitVals[idx, 1]
        distSum += d
        if inf < bestInfs or (inf == bestInfs and d < bestFitVal):
            bestInfs = inf
            bestFitVal = d
            bestIndIdx = idx
    idxEliteMut = bestIndIdx

    idx = 0
    for ind in population:
        if np.random.random() <= mutProb and idx != bestIndIdx:
            left, right = np.random.randint(low=1, high=population.shape[1], size=2)
            if left > right:
                left, right = right, left

            while left < right:
                tmp = population[idx, left]
                population[idx, left] = population[idx, right]
                population[idx, right] = tmp
                left += 1
                right -= 1

        if np.random.random() < mutProb / 10 and idx != bestIndIdx:
            np.random.shuffle(ind[1:])

        allFitVals[idx] = fitness(ind, distanceMatrix)

        if allFitVals[idx][1] < allFitVals[idxEliteMut][1]:
            bestFitVal = allFitVals[idx][0]
            idxEliteMut = idx
        elif allFitVals[idx][1] == allFitVals[idxEliteMut][1]:
            if allFitVals[idx][0] < bestFitVal:
                bestFitVal = allFitVals[idx][0]
                idxEliteMut = idx
        idx += 1
    return allFitVals, idxEliteMut

@njit()
def fitSharing(neighbors, ind, radius, alpha):
    res = 1.0

    if radius < 1:
        return res

    for neighbor in neighbors:
        dist = distance(ind, neighbor)
        if dist < radius:
            res += 1 - (dist/radius)**alpha

    return res

@njit()
def elimination2(population, kTournament, numOffspring, fitVals, popNum, idxElite, shapePar, radius):
    """ Performs k-Tournament WITHOUT replacement with elitism to guarantee survival of the best individual"""

    survivors = np.empty((popNum, population.shape[1]), dtype=np.uint16)
    idxSurvivors = np.empty(popNum, dtype=np.uint16)

    survivors[0] = population[idxElite]
    idxSurvivors[0] = idxElite

    fitShareVals = np.empty(shape=(kTournament, 2), dtype=np.float64)
    for k in range(1, popNum):

        loopCount = 0
        while loopCount < 100:
            tournament = np.random.randint(0, population.shape[0], size=kTournament)
            idxWinner = 0

            for idx in range(kTournament):
                fitShareVals[idx, 0] = fitVals[tournament[idx], 0] * fitSharing(survivors[:k], population[tournament[idx]], radius, shapePar)
                fitShareVals[idx, 1] = fitVals[tournament[idx], 1]

            for i in range(1, kTournament):
                if fitShareVals[idxWinner, 1] > fitShareVals[i, 1]:
                    idxWinner = i
                elif fitShareVals[idxWinner, 1] == fitShareVals[i, 1]:
                    if fitShareVals[idxWinner, 0] > fitShareVals[i, 0]:
                        idxWinner = i

            # Check whether winner has already survived
            if not containsArr(survivors[:k], population[tournament[idxWinner]]):
                break

            loopCount += 1

        idxSurvivors[k] = tournament[idxWinner]
        survivors[k] = population[tournament[idxWinner]]

    return survivors, fitVals[idxSurvivors]

class r0948769:
    """ Class that contains the genetic algorithm alongside the hyperparameters as the class attributes.
        It uses the class Reporter to report and log statistics of each run to r0948769.csv
        After a hard constraint of 300seconds, the genetic algorithm is forced to stop"""

    def __init__(self, popNum=50, mutProb=0.5, kTournament=3, genLimit=100, numNeighbors=20, shapePar = 1.0, radius=25):
        self.reporter = Reporter.Reporter(self.__class__.__name__)

        # Hyperparameters
        self.popNum = popNum
        self.numOffspring = self.popNum
        self.mutProb = mutProb
        self.kTournament = kTournament  # Used for selection, elimination & LSO
        self.numNeighbors = numNeighbors
        self.shapePar = shapePar
        self.radius = radius

        self.genLimit = genLimit

    def optimize(self, filename):
        """ This function contains the genetic algorithm's main loop and also calls on Reporter to log
        the statistics of every run in a .csv file
        """
        # Read distance matrix from file.
        file = open(filename)
        distanceMatrix = np.loadtxt(file, delimiter=",")
        file.close()

        numCities = distanceMatrix.shape[0]

        if (self.popNum % 2) != 0:
            self.popNum += 1
            self.numOffspring = self.popNum

        t0 = time.time()
        population = initRandom(self.popNum, numCities)
        fitVals = fitnessPop(population, distanceMatrix)
        numInd=int(self.popNum*0.10)
        inversionLSO(population, fitVals, self.numNeighbors, distanceMatrix, numInd, self.kTournament)
        print("Init time =", time.time() - t0)

        generation = 0
        loadingVar = -1
        meanArr = np.empty(shape=self.genLimit, dtype=np.float64)
        verbose = False

        inputNumNeighbors = self.numNeighbors
        inputMutProb = self.mutProb
        prevBestObj = np.inf
        stagnationCounter = 0
        multiLSO = False

        while generation < self.genLimit:
            # MAIN LOOP
            t0 = time.time()
            parents = selection(population, self.kTournament, fitVals)
            t1 = time.time() - t0

            t0 = time.time()
            popAndOff = recomb1(population, parents, self.numOffspring)
            t2 = time.time() - t0

            t0 = time.time()
            fitVals, idxElite = mutation(popAndOff, self.mutProb, fitVals, distanceMatrix)
            t3 = time.time() - t0

            if verbose:
                print("selection time = ", t1, "\n",
                      "recombination time = ", t2, "\n",
                      "mutation time = ", t3, "\n")
            elif generation == 0:
                print("first selection time = ", t1, "\n",
                      "first recombination time = ", t2, "\n",
                      "first mutation time = ", t3, "\n")

            # LSO can change idxElite, code does not take this into account
            t0 = time.time()
            if generation != 0:
                if multiLSO:
                    print('SWAP LSO ON')
                    LSO(popAndOff, fitVals, self.numNeighbors, distanceMatrix, numInd, self.kTournament+2)
                else:
                    inversionLSO(popAndOff, fitVals, self.numNeighbors, distanceMatrix, numInd, self.kTournament+2)

            idxElite = idxElite = np.lexsort((fitVals[:, 0], fitVals[:, 1]))[0]

            population, fitVals = elimination2(popAndOff, self.kTournament, self.numOffspring, fitVals, self.popNum, idxElite, self.shapePar, self.radius)

            idxSorted = np.lexsort((fitVals[:, 0], fitVals[:, 1]))

            if verbose:
                print('LSO + elim + np.lexsort time = ', time.time() - t0)
            elif generation == 0:
                print("first LSO + elim + np.lexsort time = ", time.time() - t0)

            meanObjective = np.mean(fitVals[:, 0])

            if fitVals[idxSorted[0]][1] < 1:
                bestObjective = fitVals[idxSorted[0]][0]
            else:
                bestObjective = -1

            bestSolution = population[idxSorted[0]]

            if (1 -(bestObjective)/prevBestObj) < 0.005:
                stagnationCounter += 1
                if self.numNeighbors < 100_000 and stagnationCounter > 5:
                    self.numNeighbors = int(self.numNeighbors*1.25)
                    print(self.numNeighbors, "neighbors")
                if self.mutProb < 0.8 and stagnationCounter > 5:
                    self.mutProb *= 1.1
                    print(self.mutProb, "mutProb")
                if stagnationCounter > 10:
                    multiLSO = True
                if stagnationCounter >= 20 and stagnationCounter % 20 == 0:
                    print('Random Population Injected')
                    injectLSOIndividuals(population, fitVals, distanceMatrix, numIndividualGenerated=25, numNeighbors=1000*1.5**(stagnationCounter//20), invLSO=True, kTournament=self.kTournament, pReplace=0.30)
            else:
                stagnationCounter = 0
                multiLSO = False
                if self.numNeighbors > 2000:
                    self.numNeighbors = int(self.numNeighbors/2)
                if self.mutProb > 0.3:
                    self.mutProb *= 0.60

            prevBestObj = bestObjective

            generation += 1

            #Loading Screen
            if loadingVar != (generation * 100) // self.genLimit:
                loadingVar = (generation * 100) // self.genLimit
                if self.radius > int(0.02*distanceMatrix.shape[0]):
                    self.radius = int(population.shape[1]*(1-loadingVar/100)**2)
                    print('RADIUS: ', self.radius)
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
                print("TIME LIMIT REACHED")
                break

        # Your code here.
        print(population, '\n',
              fitVals)
        dists = np.empty(shape=population.shape[0])
        for k in range(dists.shape[0]):
            dists[k] = distance(bestSolution, population[k])
        print(dists, '\n',
              'MEAN DIST: ', np.mean(dists), 'STD DIST: ', np.std(dists))
        return bestObjective, fitVals


__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"
if __name__ == '__main__':
    solver = r0948769(popNum=100, mutProb=0.15, kTournament=4, genLimit=1000, numNeighbors=500, shapePar=0.5, radius=100)

    t0 = time.time()
    res = solver.optimize("tour250.csv")
    t1 = time.time()
    print(res[0])
    print(t1 - t0)

    drawHist = True
    if drawHist:
        plt.figure(figsize=(10, 6))
        plt.hist(res[1][:, 0], bins=20, edgecolor='black')

        plt.xlabel("Fitness value")
        plt.ylabel("Number of individuals")
        plt.title("Fitness Distribution of Final Generation")
        plt.grid(axis='y', alpha=0.3)
        plt.show()
