graph = {
    "A": ["B", "C"],
    "B": ["D"],
    "C": ["Restaurant"],
    "D": ["Restaurant"],
    "Restaurant": []
}

heuristic = {
    "A": 8,
    "B": 4,
    "C": 6,
    "D": 2,
    "Restaurant": 0
}

def greedy_search(graph, heuristic, start):

    current = start

    while current != "Restaurant":

        print("Current:", current)

        neighbors = graph[current]
        next_node = neighbors[0]

        for neighbor in neighbors:
            if heuristic[neighbor] < heuristic[next_node]:
                next_node = neighbor

        current = next_node

    print("Current:", current)
    print("Reached: Restaurant")

greedy_search(graph, heuristic, "A")