graph = {
    "A": ["B", "C"],
    "B": ["D", "E"],
    "C": ["F"],
    "D": ["G"],
    "E": [],
    "F": [],
    "G": []
}

heuristic = {
    "A": 7,
    "B": 4,
    "C": 6,
    "D": 2,
    "E": 5,
    "F": 3,
    "G": 0
}

current = "A"

print("Starting at:", current, "Heuristic:", heuristic[current])

while heuristic[current] != 0:

    neighbors = graph[current]
    best = neighbors[0]

    for neighbor in neighbors:
        if heuristic[neighbor] < heuristic[best]:
            best = neighbor

    if heuristic[best] < heuristic[current]:
        current = best
        print("Move to:", current, "Heuristic:", heuristic[current])
    else:
        break

print("Stopped at:", current, "Heuristic:", heuristic[current])