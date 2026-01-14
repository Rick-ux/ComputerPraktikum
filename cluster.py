import argparse
import csv 
import time
import os
import matplotlib.pyplot as plt
import math

def handleConsoleArgs() -> None:
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "-d", "--delta",
        type=float,
        default=0.05,
        help="Delta-Wert"
    )

    parser.add_argument(
        "-e", "--eps",
        type=float,
        default=3.0,
        help="Epsilon-Wert"
    )

    parser.add_argument(
        "-t", "--tau",
        type=float,
        default=2.0,
        help="Tau-Wert"
    )

    parser.add_argument(
        "datasetname",
        type=str,
        help="Name des Datensatzes"
    )

    args = parser.parse_args()

    return args.delta, args.eps, args.tau, args.datasetname

def pointsToCellsAndDensities(points, delta):
    cellsWithPoints = {}
    cellsWithDensity = {}

    for point in points:
        index = tuple(int((xi+1)/(2*delta)) for xi in point)

        if index not in cellsWithPoints:
            cellsWithPoints[index] = []
        cellsWithPoints[index].append(point)
    for cell in cellsWithPoints:
        h = len(cellsWithPoints[cell])
        cellsWithDensity[cell] = h

    return cellsWithPoints, cellsWithDensity

def getCellsinMrho(densities, k_rho):
    return {cell for cell, h in densities.items() if h >= k_rho}

def getCategories(cells, d, tau):
    offsets = genOffsets(d, tau)

    Bs = []
    ordered = set()

    for cell in cells:
        if cell in ordered:
            continue

        stack = [cell]
        component = set()
        ordered.add(cell)

        while stack:
            c = stack.pop()
            component.add(c)

            for offset in offsets:
                neighbor = tuple(c[i] + offset[i] for i in range(len(c)))
                if neighbor in cells and neighbor not in ordered:
                    ordered.add(neighbor)
                    stack.append(neighbor)

        Bs.append(component)

    return Bs

def genOffsets(d, k):
    if d == 0:
        return [()]

    smaller = genOffsets(d - 1, k)
    result = []

    for s in smaller:
        for o in range(-k, k + 1):
            result.append(s + (o,))
    
    return result

def connected_components(M_rho, k):
    M_rho = list(M_rho)
    n = len(M_rho)

    parent = list(range(n))
    rank = [0] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path compression
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            else:
                parent[rb] = ra
                if rank[ra] == rank[rb]:
                    rank[ra] += 1

    def chebyshev(p, q):
        d = 0
        for i in range(len(p)):
            v = abs(p[i] - q[i])
            if v > d:
                d = v
                if d > k:
                    return False
        return True

    # Union phase
    for i in range(n):
        pi = M_rho[i]
        for j in range(i + 1, n):
            if chebyshev(pi, M_rho[j]):
                union(i, j)

    # Collect components
    comps = {}
    for i in range(n):
        r = find(i)
        if r in comps:
            comps[r].add(M_rho[i])
        else:
            comps[r] = {M_rho[i]}

    return list(comps.values())

def cells_tau_adjacent(c1, c2, delta, tau):
    for i in range(len(c1)):
        if (abs(c1[i] - c2[i]) - 1) * 2 * delta > tau:
            return False
    return True

def getCategories2(cells, delta, tau):
    cells = set(cells)
    Bs = []
    ordered = set()

    for cell in cells:
        if cell in ordered:
            continue

        stack = [cell]
        component = set()
        ordered.add(cell)

        while stack:
            c = stack.pop()
            component.add(c)

            for n in cells:
                if n in ordered:
                    continue
                if cells_tau_adjacent(c, n, delta, tau):
                    ordered.add(n)
                    stack.append(n)

        Bs.append(component)

    return Bs

def getMaxDensity(densities, cells):
    return max(densities[cell] for cell in cells)

def eliminateNoise(components, densities, rho, eps):
    noNoiseComponents = []
    threshold = rho + eps

    for B in components:
        if getMaxDensity(densities, B) >= threshold:
            noNoiseComponents.append(B)

    return noNoiseComponents

def toOutputFormat(clusters, cell_dict, data):
    points = []
    clustered_points = set()

    for i, cluster in enumerate(clusters, start=1):
        for cell in cluster:
            for point in cell_dict[cell]:
                points.append([i] + point)
                clustered_points.add(tuple(point))  # hashable

    # Add unclustered points
    for point in data:
        if tuple(point) not in clustered_points:
            points.append([0] + point)

    return points

def getMaxDensityGlobal(densities):
    if not densities:
        return 0.0
    return max(densities.values())

def genImages(data, folder='./images'):
    # Erwartet: [[cluster, x, y], ...]
    if len(data) == 0 or len(data[0]) < 3:
        return

    os.makedirs(folder, exist_ok=True)

    # --- Alle Punkte (ohne Clusterfarben) ---
    xs = [row[1] for row in data]
    ys = [row[2] for row in data]

    plt.figure(figsize=(6, 6))
    plt.scatter(xs, ys, c='blue', s=30)
    plt.title("Data Points")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.savefig(os.path.join(folder, "data.png"))
    plt.close()

    # --- Punkte nach Clustern ---
    plt.figure(figsize=(6, 6))

    clusters = sorted(set(row[0] for row in data))

    for cluster in clusters:
        xs = [row[1] for row in data if row[0] == cluster]
        ys = [row[2] for row in data if row[0] == cluster]
        plt.scatter(xs, ys, label=str(cluster), s=30)

    plt.title("Points by Cluster")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend(title="Cluster")
    plt.grid(True)
    plt.savefig(os.path.join(folder, "results.png"))
    plt.close()

def main():
    delta, epsF, tau, path = handleConsoleArgs()
    points = []
    
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=',', skipinitialspace=True)
        for row in reader:
            points.append([float(x) for x in row])

    d = len(points[0])

    start = time.time()
    cellsWithData, cellsWithDensities = pointsToCellsAndDensities(points, delta)
    
    # init parameters for iteration
    h_max = getMaxDensityGlobal(cellsWithDensities)
    eps = epsF * (h_max**0.5)
    rho_step = 1

    rho = 0

    while True:
        M_rho = getCellsinMrho(cellsWithDensities, rho)
        clusters = getCategories(M_rho, d, math.ceil(tau / 2))
        no_noise_clusters = eliminateNoise(clusters, cellsWithDensities, rho, eps)

        if len(no_noise_clusters) != 1:
            break
        rho += rho_step
    
    output = toOutputFormat(no_noise_clusters, cellsWithData, points)

    print("Laufzeit: {:.5f} Sekunden".format(time.time() - start))
    genImages(output)

main()
