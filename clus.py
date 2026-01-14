import argparse
import csv 
import time
import os
import matplotlib.pyplot as plt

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
        default=2.000001,
        help="Tau-Wert"
    )

    parser.add_argument(
        "datasetname",
        type=str,
        help="Name des Datensatzes"
    )

    args = parser.parse_args()

    return args.delta, args.eps, args.tau, args.datasetname

def dataToCells(data, delta) -> dict[tuple, list]:
    cells = {}

    for i, x in enumerate(data):
        cell = tuple(int((xi + 1.0) / delta) for xi in x)

        if cell not in cells:
            cells[cell] = []
        cells[cell].append(i)

    return cells

def computeDensityOfCells(cells, n, d, delta):
    densities = {}
    norm = n * (2.0**d) * (delta**d)

    for cell, indices in cells.items():
        densities[cell] = len(indices) / norm

    return densities

def getMaxDensity(densities):
    if not densities:
        return 0.0
    return max(densities.values())

def makeSetMrho(densities, rho):
    return {cell for cell, h in densities.items() if h >= rho}

def getCategories(cells, delta, d, tau):
    k = int((tau / (2.0 * delta)) + 1e-9)
    offsets = genOffsets(d, k)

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

def eliminateNoise(components, densities, cell_dict, rho, eps):
    noNoiseComponents = []
    threshold = rho + 2.0 * eps

    for B in components:
        for cell in B:
            if densities[cell] >= threshold and len(cell_dict[cell]) > 0:
                noNoiseComponents.append(B)
                break

    return noNoiseComponents

def iterationProcess(densities, delta, cell_dict, epsilon, tau, n, d):
    h_max = getMaxDensity(densities)

    eps = epsilon * (h_max ** 0.5)
    tau_scaled = tau * delta
    incrementOfRho = 1.0 / (n * (2.0**d) * (delta**d))

    rho = 0.0

    while True:
        nonEmptyCells = makeSetMrho(densities, rho)
        components = getCategories(nonEmptyCells, delta, d, tau_scaled)
        stable = eliminateNoise(components, densities, cell_dict, rho, eps)

        if len(stable) != 1:
            return stable, rho

        rho += incrementOfRho

def labeling(cell_dict, stable_components, n):
    labels = [0] * n

    for cluster_id, cells in enumerate(stable_components, start=1):
        for cell in cells:
            for point_idx in cell_dict[cell]:
                labels[point_idx] = cluster_id

    return labels

def genImages(points, labels, folder='./images'):
    if(len(points[0]) != 2):
        return

    os.makedirs(folder, exist_ok=True)
    
    plt.figure(figsize=(6,6))
    points_array = list(zip(*points))
    plt.scatter(points_array[0], points_array[1], c='blue', s=30)
    plt.title("Data Points")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.savefig(os.path.join(folder, "data.png"))
    plt.close()
    
    plt.figure(figsize=(6,6))
    unique_labels = sorted(set(labels))
    
    for i, label in enumerate(unique_labels):
        xs = [points[j][0] for j in range(len(points)) if labels[j] == label]
        ys = [points[j][1] for j in range(len(points)) if labels[j] == label]
        plt.scatter(xs, ys, label=str(label), s=30)
    
    plt.title("Points by Labels")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend(title="Label")
    plt.grid(True)
    plt.savefig(os.path.join(folder, "results.png"))
    plt.close()

def main() -> None:
    delta, eps, tau, path = handleConsoleArgs()
    points = []
    
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter=',', skipinitialspace=True)
        for row in reader:
            points.append([float(x) for x in row])
    
    n = len(points)
    d = len(points[0])

    start = time.time()

    cell_dict = dataToCells(points, delta)
    densities = computeDensityOfCells(cell_dict, n, d, delta)

    stable_components, rho_star = iterationProcess(densities, delta, cell_dict, eps, tau, n, d)

    labels = labeling(cell_dict, stable_components, n)

    print(f"Laufzeit: {time.time() - start}s")

    genImages(points, labels)

if __name__ == "__main__":
    main()