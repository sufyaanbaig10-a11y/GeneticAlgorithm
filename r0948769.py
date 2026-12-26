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
    """
    Checks whether the given array is present inside the given array of arrays.
    """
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
    """Checks whether a value, is present inside the given array"""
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
    n = ind.shape[0]
    length = 0.0

    for idx in range(ind.shape[0]):
        length += distanceMatrix[ind[idx % n], ind[(idx + 1) % n]]

    return length

@njit()
def fitnessPop(population, distanceMatrix):
    """
    This function calculate the finess values of the given population
    """
    fitVals = np.zeros((population.shape[0]))
    for idx in range(population.shape[0]):
        fitVals[idx] = fitness(population[idx], distanceMatrix)
    return fitVals

@njit()
def distance(ind1, ind2):
    """
    Calculates the distance between the two given individuals based on
    the number of sharing vertices
    """
    vertArr = np.empty(shape=(ind1.shape[0]), dtype=np.uint16)
    lenTour = ind1.shape[0]

    dist = 0

    vertArr[ind1[-1]] = ind1[0]

    for idx in range(lenTour - 1):
        vertArr[ind1[idx]] = ind1[idx+1]

    for idx in range(lenTour):
        if vertArr[ind2[idx]] != ind2[(idx+1)%lenTour]:
            dist += 1

    return dist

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
############################

@njit(parallel=True)
def LSO_2opt(population, fitVals, numNeighbors, distanceMatrix, numInd, kTournament):
    """ This Local Search Operator uses the 2-opt for the TSP, where it breaks two vertices, rejoins them in the only way
    possible, which reverses the segment between the broken vertices. Once it finds a shorter path it keeps iterating the LSO
    on this shorter path/individual.
    The LSO is performed on a subset of the population chosen by #numInd k-Tournaments.

    Mutates: population, fitVals
    """
    idxChosenInd = np.empty(shape=numInd, dtype=np.uint16)
    n = population.shape[1]

    for k in range(numInd):
        while True:
            tournament = np.random.randint(0, population.shape[0], size=kTournament)
            idxWinner = tournament[0]

            for i in tournament[1:]:
                if fitVals[idxWinner] > fitVals[i]:
                    idxWinner = i

            # Check whether winner has already survived
            if not contains(idxChosenInd[:k], idxWinner):
                break
        idxChosenInd[k] = idxWinner

    for idx in prange(idxChosenInd.shape[0]):

        idxInd = idxChosenInd[idx]

        localOptimum = fitVals[idxInd]
        for idx1 in range(numNeighbors):
            left = np.random.randint(1, population.shape[1])
            right = np.random.randint(1, population.shape[1])

            while left >= right:
                left = np.random.randint(1, population.shape[1])
                right = np.random.randint(1, population.shape[1])
            a = left
            b = right

            rollVar = np.random.randint(0, n)

            neighbor = np.roll(population[idxInd], rollVar)

            while left < right:
                temp = neighbor[left]
                neighbor[left] = neighbor[right]
                neighbor[right] = temp

                left += 1
                right -= 1

            newFitVal = fitness(neighbor, distanceMatrix)
            if newFitVal < localOptimum:
                if rollVar < a or rollVar > b:
                    population[idxInd] = np.roll(neighbor, -rollVar)
                else:
                    population[idxInd] = np.roll(neighbor, -(a+b-rollVar))
                localOptimum = newFitVal

        fitVals[idxInd] = localOptimum

    return None

@njit(parallel=True)
def LSO_nodeSwap(population, fitVals, numNeighbors, distanceMatrix, numInd, kTournament):
    idxChosenInd = np.empty(shape=numInd, dtype=np.uint16)
    n = population.shape[1]

    for k in range(numInd):
        while True:
            tournament = np.random.randint(0, population.shape[0], size=kTournament)
            idxWinner = tournament[0]

            for i in tournament[1:]:
                if fitVals[idxWinner] > fitVals[i]:
                    idxWinner = i

            # Check whether winner has already survived
            if not contains(idxChosenInd[:k], idxWinner):
                break
        idxChosenInd[k] = idxWinner

    for idx in prange(idxChosenInd.shape[0]):
        idxInd = idxChosenInd[idx]

        best = population[idxInd]
        localOptimum = fitVals[idxInd]
        for idx1 in range(numNeighbors):
            left = np.random.randint(1, n)
            right = np.random.randint(1, n)

            while left == right:
                right = np.random.randint(1, n)

            if left>right:
                left, right = right, left

            if right - left > 1:
                idxA = np.arange(left - 1, left + 2) % n
                idxB = np.arange(right - 1, right + 2) % n
                distPreSwap = fitness(best[idxA], distanceMatrix) + fitness(best[idxB], distanceMatrix)
                best[left], best[right] = best[right], best[left]
                distPostSwap = fitness(best[idxA], distanceMatrix) + fitness(best[idxB], distanceMatrix)
            else:
                idxA = np.arange(left - 1, left + 3) % n
                distPreSwap = fitness(best[idxA], distanceMatrix)
                best[left], best[right] = best[right], best[left]
                distPostSwap = fitness(best[idxA], distanceMatrix)

            newFitVal = localOptimum - distPreSwap + distPostSwap

            if newFitVal > localOptimum:
                best[left], best[right] = best[right], best[left]
            else:
                localOptimum = newFitVal

        population[idxInd] = best
        fitVals[idxInd] = localOptimum

    return population

@njit(parallel=True)
def LSO_3opt(population, fitVals, distanceMatrix, maxFailCount):
    """
    This Local Search Operator performs a pure 3-opt move that searches for a shorter path/individual.
    This due to the fact that if a tour is 2-opt optimized only pure 3-opt (or higher k-opt)
    moves can optimize it further. Furthermore the move used here does not reverse any of the chosen
    segments which makes it more stable for using it on the asymmetric TSP.

    Mutates: population, fitVals
    """
    n = distanceMatrix.shape[0]

    for idxInd in prange(population.shape[0]):
        neighbor = population[idxInd]

        # This fail count counts consecutive tries it did NOT found a better individual
        failCount = 0
        while failCount < maxFailCount:
            initRandIdx = True

            while initRandIdx:
                a = np.random.randint(low=0, high=n)
                b = np.random.randint(low=0, high=n)
                if a != b:
                    initRandIdx = False

            if a > b:
                a, b = b, a

            # stores the greatest value of delLength - addLength
            bestGains = 0.0
            bestIdxC = a

            for c in range(a):
                delLength = distanceMatrix[neighbor[a], neighbor[a + 1]] + distanceMatrix[
                    neighbor[b], neighbor[(b + 1) % n]] + distanceMatrix[neighbor[c], neighbor[(c + 1) % n]]
                addLength = distanceMatrix[neighbor[a], neighbor[(b + 1) % n]] + distanceMatrix[
                    neighbor[c], neighbor[a + 1]] + distanceMatrix[neighbor[b], neighbor[(c + 1) % n]]
                if delLength - addLength > bestGains:
                    bestGains = delLength - addLength
                    bestIdxC = c

            for c in range(b+1, n):
                delLength = distanceMatrix[neighbor[a], neighbor[a + 1]] + distanceMatrix[
                    neighbor[b], neighbor[(b + 1) % n]] + distanceMatrix[neighbor[c], neighbor[(c + 1) % n]]
                addLength = distanceMatrix[neighbor[a], neighbor[(b + 1) % n]] + distanceMatrix[
                    neighbor[c], neighbor[a + 1]] + distanceMatrix[neighbor[b], neighbor[(c + 1) % n]]
                if delLength - addLength > bestGains:
                    bestGains = delLength - addLength
                    bestIdxC = c

            if bestGains < 1e-9:
                failCount += 1

            elif bestGains > 1e-9:
                failCount = 0
                neighbor = np.empty(shape=population.shape[1], dtype=np.uint16)
                if bestIdxC > b:
                    neighbor[0:a+1] = population[idxInd][0:a+1]
                    neighbor[a+1:bestIdxC-b+a+1] = population[idxInd][b+1:bestIdxC+1]
                    neighbor[a+1+bestIdxC-b: b-a+a+1+bestIdxC-b] = population[idxInd][a+1:b+1]
                    neighbor[b-a+a+1+bestIdxC-b:] = population[idxInd][bestIdxC+1:]
                else:
                    neighbor[0:bestIdxC+1] = population[idxInd][0:bestIdxC+1]
                    neighbor[bestIdxC+1: bestIdxC+1 + (b-a)] = population[idxInd][a+1:b+1]
                    neighbor[bestIdxC+1 + (b-a): bestIdxC+1 + (b-a) + (a-bestIdxC)] = population[idxInd][bestIdxC+1:a+1]
                    neighbor[bestIdxC+1 + (b-a) + (a-bestIdxC): ] = population[idxInd][b+1:]
                population[idxInd] = neighbor
                fitVals[idxInd] -= bestGains

    return None

@njit()
def selection(population, kTournament, fitVals, mutArr):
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
    mutArrParents = np.empty((numParents), dtype=np.float64)

    for k in range(numParents):
        tournament = np.random.randint(0, population.shape[0], size=kTournament)

        idxWinner = tournament[0]
        for i in tournament[1:]:
            if fitVals[idxWinner] > fitVals[i]:
                idxWinner = i
        parents[k] = population[idxWinner]
        mutArrParents[k] = mutArr[idxWinner]

    return parents, mutArrParents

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
def recombMutArr(p1, p2, a, b, alpha):
        """Produces two asymmetric child mutation rates from parents p1 and p2
        using BLX-alpha, clamped to [a, b]."""

        # Independent asymmetric weights in [-alpha, 1 + alpha]
        w1 = -alpha + (1.0 + 2.0 * alpha) * np.random.rand()
        w2 = -alpha + (1.0 + 2.0 * alpha) * np.random.rand()

        c1 = w1 * p1 + (1.0 - w1) * p2
        c2 = w2 * p1 + (1.0 - w2) * p2

        # Clamp to [a, b]
        if c1 < a:
            c1 = a
        elif c1 > b:
            c1 = b

        if c2 < a:
            c2 = a
        elif c2 > b:
            c2 = b

        return c1, c2

@njit()
def recomb1(population, parents, numOffspring, mutArrParents, mutProbRange, mutArr, distanceMatrix):
    """ Recombination method, it is based on Order Crossover, see book

    Invariants: population, parents

    Creates: Offspring

    :param population:
    :param parents:
    :return: Returns a concatenated 2D-array using np.concatenate(population, offspring) which contains
             the population and its offspring
    """
    # np.random.seed(seed=0)

    a = mutProbRange[0]
    b = mutProbRange[1]

    order = np.arange(parents.shape[0])
    np.random.shuffle(order)

    offspring = np.empty(shape=(numOffspring, population.shape[1]), dtype=np.uint16)
    mutArrOffspring = np.empty(shape=(numOffspring), dtype=np.float64)

    for idx in range(0, order.shape[0], 2):
        p1 = parents[order[idx]]
        p2 = parents[order[idx + 1]]

        offspring[idx] = edgeRecombination(np.roll(p1, np.random.randint(0, p1.shape[0])), np.roll(p2, -np.random.randint(0, p1.shape[0])), distanceMatrix)
        offspring[idx + 1] = edgeRecombination(np.roll(p2, np.random.randint(0, p2.shape[0])), np.roll(p1, -np.random.randint(0, p1.shape[0])), distanceMatrix)

        if np.random.rand() < 0.5:
            mutArrOffspring[idx] = mutArrParents[order[idx]]
        else:
            mutArrOffspring[idx] = mutArrParents[order[idx + 1]]

        if np.random.rand() < 0.5:
            mutArrOffspring[idx+1] = mutArrParents[order[idx]]
        else:
            mutArrOffspring[idx+1] = mutArrParents[order[idx + 1]]

    return np.concatenate((population, offspring)), np.concatenate((mutArr, mutArrOffspring))

@njit()
def edgeRecombination(p1, p2, distanceMatrix):
    """ Directed edge recombination: only follows edges in the direction a parent uses them,
    and only if they are feasible.

    1. A successor shared by both parents is always taken.
    2. Otherwise the parent successor with the fewest remaining options is taken.
    3. At a dead end, the cheapest unvisited city is taken.
    :return: child with city 0 at index 0
    """
    n = p1.shape[0]
    succ = np.empty((n, 2), dtype=np.int64)
    for i in range(n):
        succ[p1[i], 0] = p1[(i + 1) % n]
        succ[p2[i], 1] = p2[(i + 1) % n]

    visited = np.zeros(n, dtype=np.bool_)
    child = np.empty(n, dtype=np.uint16)
    current = np.random.randint(n)
    child[0] = current
    visited[current] = True

    for pos in range(1, n):
        first, second = succ[current, 0], succ[current, 1]
        ok1 = not visited[first] and distanceMatrix[current, first] < 1e9
        ok2 = not visited[second] and distanceMatrix[current, second] < 1e9
        nxt = -1

        if ok1 and ok2 and first != second:
            options1 = 0
            options2 = 0
            for k in range(2):
                c = succ[first, k]
                if not visited[c] and distanceMatrix[first, c] < 1e9:
                    options1 += 1
                c = succ[second, k]
                if not visited[c] and distanceMatrix[second, c] < 1e9:
                    options2 += 1
            # a city with no onward option is a last resort
            if options1 == 0:
                options1 = 3
            if options2 == 0:
                options2 = 3
            if options1 < options2:
                nxt = first
            elif options2 < options1:
                nxt = second
            else:
                nxt = first if np.random.random() < 0.5 else second
        elif ok1:
            nxt = first
        elif ok2:
            nxt = second
        else:
            best = np.inf
            for city in range(n):
                if not visited[city] and distanceMatrix[current, city] < best:
                    best = distanceMatrix[current, city]
                    nxt = city

        child[pos] = nxt
        visited[nxt] = True
        current = nxt

    idxZero = np.argmax(child == 0)
    return np.roll(child, -idxZero)

@njit()
def mutate_mutProb(mutArr, a, b):
    sigma = (b-a)/30
    for idx in range(mutArr.shape[0]):
        mutVal = mutArr[idx] + sigma*np.random.randn()

        while (mutVal < a or mutVal > b):
            mutVal = mutArr[idx] + sigma*np.random.randn()

        mutArr[idx] = mutVal
    return None

@njit()
def mutation(population,  mutArr, fitVals, distanceMatrix):
    """ Performs mutation to the population (excluding the best individual) where chance of mutating an individual equals mutProb.
    The mutation it performs is called double bridging which is a 4-opt move. This was chosen because it should be more potent than
    the LS operator used as then the mutation can help an individual jump out of a local minima.

    Mutates: population

    Creates & Mutates: totFitVals

    Invariant: distanceMatrix, mutProb """

    totPop = population.shape[0]
    numParents = fitVals.shape[0]

    allFitVals = np.empty((totPop), dtype=fitVals.dtype)
    allFitVals[:numParents] = fitVals

    for idx in range(totPop - numParents):
        allFitVals[idx + numParents] = fitness(population[idx + numParents], distanceMatrix)

    bestFitVal = allFitVals[0]
    bestIndIdx = 0

    for idx in range(1, totPop):
        d = allFitVals[idx]
        if d < bestFitVal:
            bestFitVal = d
            bestIndIdx = idx
        idxEliteMut = bestIndIdx

    idx = 0
    for ind in population:
        mutProb = mutArr[idx]
        if np.random.random() <= mutProb and idx != bestIndIdx:

            idxArr = np.random.choice(population.shape[1], size=4, replace=False)
            idxArr.sort()
            a, b, c, d = idxArr[0], idxArr[1], idxArr[2], idxArr[3]

            ind = np.concatenate((ind[0:a+1], ind[c+1:d+1], ind[b+1:c+1], ind[a+1:b+1], ind[d+1:]))

            population[idx] = ind
            allFitVals[idx] = fitness(ind, distanceMatrix)

            if allFitVals[idx] < bestFitVal:
                idxEliteMut = idx
        idx += 1

    return allFitVals, idxEliteMut

@njit()
def fitSharing(neighbors, ind, radius, alpha):
    """This function returns (1 + Beta) which is multiplied with the fitness value to promote diversity between individuals

    :param neighbors: Given array of individuals, used to check if they are in the neighborhood of the given individual
    :param ind: given individual whose neighborhood this function inspects
    :param radius: the radius of the neighborhood around the given individual
    :param alpha: shape parameter for the fitness sharing, the greater alpha the greater the penalty from fitness sharing
    :return: Returns a coefficient which is used to update the fitness value depending on the number of "alike" individuals in the neighborhood
    """
    res = 1.0

    if radius < 1:
        return res

    for neighbor in neighbors:
        dist = distance(ind, neighbor)
        if dist < radius:
            res += 1 - (dist/radius)**alpha

    return res

@njit()
def elimination2(population, kTournament, numOffspring, fitVals, popNum, idxElite, shapePar, radius, mutArr):
    """ Performs k-Tournament WITHOUT replacement with elitism to guarantee survival of the best individual"""

    # Bug that needs fix: Right now there is no guarantee of duplicates being handled, but the chance of them slipping by is very low

    survivors = np.empty((popNum, population.shape[1]), dtype=np.uint16)
    idxSurvivors = np.empty(popNum, dtype=np.uint16)

    survivors[0] = population[idxElite]
    idxSurvivors[0] = idxElite

    fitShareVals = np.empty(shape=(kTournament), dtype=np.float64)
    for k in range(1, popNum):

        loopCount = 0
        while loopCount < 100:
            tournament = np.random.randint(0, population.shape[0], size=kTournament)
            idxWinner = 0

            for idx in range(kTournament):
                fitShareVals[idx] = fitVals[tournament[idx]] * fitSharing(survivors[:k], population[tournament[idx]], radius, shapePar)

            for i in range(1, kTournament):
                if fitShareVals[idxWinner] > fitShareVals[i]:
                    idxWinner = i

            # Check whether winner has already survived
            if not containsArr(survivors[:k], population[tournament[idxWinner]]):
                break

            loopCount += 1

        idxSurvivors[k] = tournament[idxWinner]
        survivors[k] = population[tournament[idxWinner]]

    return survivors, fitVals[idxSurvivors], mutArr[idxSurvivors]

class r0948769:
    """ Class that contains the genetic algorithm alongside the hyperparameters as the class attributes.
        It uses the class Reporter to report and log statistics of each run to r0948769.csv
        After a hard constraint of 300seconds, the genetic algorithm is forced to stop"""

    def __init__(self, popNum=50, mutProbRange=(0.02, 0.15), kTournament=3, genLimit=100, numNeighbors=20,
                 shapePar = 1.0, radius=25, maxFailCount = 15, pGreedy=0.1):
        self.reporter = Reporter.Reporter(self.__class__.__name__)

        # Hyperparameters
        self.popNum = popNum
        self.numOffspring = self.popNum
        self.mutProbRange = mutProbRange
        self.kTournament = kTournament  # Used for selection, elimination & LSO
        self.numNeighbors = numNeighbors
        self.shapePar = shapePar
        self.radius = radius
        self.maxFailCount = maxFailCount
        self.pGreedy = pGreedy

        self.genLimit = genLimit

    def optimize(self, filename):
        """ This function contains the genetic algorithm's main loop and also calls on Reporter to log
        the statistics of every run in a .csv file
        """
        # Read distance matrix from file.
        file = open(filename)
        distanceMatrix = np.loadtxt(file, delimiter=",")
        file.close()
        distanceMatrix = np.where(np.isinf(distanceMatrix), 1e9, distanceMatrix)

        numCities = distanceMatrix.shape[0]

        if (self.popNum % 2) != 0:
            self.popNum += 1
            self.numOffspring = self.popNum

        def initGreedy(popNum, distanceMatrix):
            """ Initialization algorithm using a greedy step to introduce some "high quality individuals"

            Creates: population

            :param popNum: The number of individuals created using a greedy step
            :param distanceMatrix: Used to calculate the greedy step for all tours
            :return: Returns a population of individuals created by a greedy algorithm
            """

            # np.random.seed(seed=0)
            numCities = distanceMatrix.shape[0]
            population = np.empty(shape=(popNum, numCities), dtype=np.uint16)
            for idx in range(population.shape[0]):
                for idxTour in range(numCities):
                    if idxTour == 0:
                        population[idx, idxTour] = np.random.randint(low=0, high=numCities)
                    else:
                        verticesArr = distanceMatrix[population[idx, idxTour - 1], :]
                        idxSortedVertices = np.argsort(verticesArr)

                        for city in idxSortedVertices:
                            if not contains(population[idx, :idxTour], city):
                                population[idx, idxTour] = city
                                break

            # normalize generated tours/individuals, by rolling them such that city 0 is at index 0
            idxPop = 0
            for tour in population:
                if tour[0] != 0:
                    idxZero = 0
                    for city in tour:
                        if city == 0:
                            break
                        idxZero += 1
                    population[idxPop] = np.roll(tour, -idxZero)
                idxPop += 1

            return population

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
            mutArr = np.random.uniform(self.mutProbRange[0], self.mutProbRange[1], size=population.shape[0])
            return population, mutArr

        t0 = time.time()
        population, mutArr = initRandom()
        if self.pGreedy > 0.0:
            population[:int(self.pGreedy*self.popNum)] = initGreedy(int(self.pGreedy*self.popNum), distanceMatrix)
        fitVals = fitnessPop(population, distanceMatrix)
        numInd=int(self.popNum*0.10)
        LSO_nodeSwap(population, fitVals, self.numNeighbors, distanceMatrix, numInd, self.kTournament)
        print("Init time =", time.time() - t0)

        generation = 0
        loadingVar = -1
        verbose = False

        meanDistArr = np.zeros(shape=self.genLimit, dtype=np.uint32)
        mutProbArr = np.empty(shape=self.genLimit, dtype=np.float64)

        prevBestObj = np.inf
        stagnationCounter = 0
        use3Opt = False

        while generation < self.genLimit:
            # MAIN LOOP
            t0 = time.time()
            parents, mutArrParents = selection(population, self.kTournament, fitVals, mutArr)
            popAndOff, mutArr = recomb1(population, parents, self.numOffspring, mutArrParents, self.mutProbRange, mutArr, distanceMatrix)
            mutate_mutProb(mutArr, self.mutProbRange[0], self.mutProbRange[1])
            fitVals, idxElite = mutation(popAndOff, mutArr, fitVals, distanceMatrix)

            if verbose:
                print("selection time = ", time.time()-t0, "\n",
                      "recombination time = ", t2, "\n",
                      "mutation time = ", t3, "\n")
            elif generation == 0:
                print("first selection + recomb + mutation time = ", time.time() - t0)

            # LSO can change idxElite, code does not take this into account
            t0 = time.time()
            if generation != 0:
                if use3Opt:
                    LSO_2opt(popAndOff, fitVals, self.numNeighbors, distanceMatrix, numInd, self.kTournament)
                    LSO_3opt(popAndOff[self.popNum:], fitVals[self.popNum:], distanceMatrix, self.maxFailCount)
                    print('3OPT time: ', time.time() - t0)
                    LSO_nodeSwap(popAndOff, fitVals, 5*self.numNeighbors, distanceMatrix, numInd, self.kTournament)
                else:
                    LSO_2opt(popAndOff, fitVals, self.numNeighbors, distanceMatrix, numInd, self.kTournament)
                    LSO_nodeSwap(popAndOff, fitVals, 5*self.numNeighbors, distanceMatrix, numInd, self.kTournament)

            idxElite = np.argsort(fitVals)[0]
            population, fitVals, mutArr = elimination2(popAndOff, self.kTournament, self.numOffspring, fitVals, self.popNum, idxElite, self.shapePar, self.radius, mutArr)

            # FOR TESTING PURPOSES, SHOULD REMOVE WHEN HANDING CODE IN
            assert np.allclose(fitVals, fitnessPop(population, distanceMatrix))

            idxSorted = np.argsort(fitVals)

            if verbose:
                print('LSO + elim = ', time.time() - t0)
            elif generation == 0:
                print("first LSO + elim = ", time.time() - t0)

            meanObjective = np.mean(fitVals[fitVals<1e9])

            # Unfeasible individuals have a fitness value of -1, mostly for plotting purposes, rather than logical/numerical purposes
            if fitVals[idxSorted[0]] > 1e9:
                bestObjective = -1
            else:
                bestObjective = fitVals[idxSorted[0]]

            bestSolution = population[idxSorted[0]]

            if (1 - (bestObjective/prevBestObj)) < 0.01:
                stagnationCounter += 1
                if self.numNeighbors < 5_000 and stagnationCounter%5==0:
                    self.numNeighbors = int(1.1* self.numNeighbors)
                if stagnationCounter > 40:
                    use3Opt = True
            else:
                stagnationCounter = 0

            prevBestObj = bestObjective

            for idx in range(population.shape[0]):
                meanDistArr[generation] += distance(population[idxSorted[0]], population[idx])
            meanDistArr[generation] = (1/population.shape[0])*meanDistArr[generation]
            mutProbArr[generation] = np.mean(mutArr)

            generation += 1

            #Loading Screen
            if loadingVar != (generation * 100) // self.genLimit:
                loadingVar = (generation * 100) // self.genLimit
                print(self.numNeighbors, "neighbors")
                print(loadingVar, "%", "\n",
                      "Iteration: ", generation, "\n",
                      "Mean value: ", meanObjective, "\n",
                      "Best Value: ", bestObjective, "\n",
                      "Best Mutation Value ", mutArr[idxSorted[0]])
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

        # Print Statements for Diagnostics
        print(population, '\n', fitVals)

        dists = np.empty(shape=population.shape[0])
        for k in range(dists.shape[0]):
            dists[k] = distance(bestSolution, population[k])
        print(dists, '\n', 'MEAN DIST: ', np.mean(dists), 'STD DIST: ', np.std(dists))

        return bestObjective, fitVals[fitVals<1e9], meanDistArr[:generation-1], mutProbArr[:generation-1]


__build_hash__ = "447be2744c11fd5d50e5995e5c1801e89fee68b5f22965aecff55f0978405c24"
if __name__ == '__main__':
    solver = r0948769(popNum=30, mutProbRange=(0.05, 0.3), kTournament=4, genLimit=1000, numNeighbors=3000, shapePar=0.25, radius=200, maxFailCount=2000, pGreedy=0)

    t0 = time.time()
    res = solver.optimize("tour1000.csv")
    t1 = time.time()
    print(res[0])
    print('Total RunTime: ', t1 - t0, 's')

    drawHist = True
    drawMeanDist = True
    drawMutProb = True
    if drawHist:
        plt.figure(figsize=(10, 6))
        plt.hist(res[1], bins=20, edgecolor='black')

        plt.xlabel("Fitness value")
        plt.ylabel("Number of individuals")
        plt.title("Fitness Distribution of Final Generation")
        plt.grid(axis='y', alpha=0.3)
        plt.show()

    if drawMeanDist:
        plt.figure(figsize=(8, 5))
        plt.plot(np.arange(res[2].shape[0]), res[2], label="Mean distance wrt bestInd")

        plt.xlabel("Iteration")
        plt.ylabel("Mean distance relative to bestIndividual")
        plt.title("Relative Distance Graph")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    if drawMeanDist:
        plt.figure(figsize=(8, 5))
        plt.plot(np.arange(res[3].shape[0]), res[3], label="Mean Mutation probability of population")

        plt.xlabel("Iteration")
        plt.ylabel("MutProb")
        plt.title("Self Adaptivity Plot")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

