locations = {
    "A": {"g": 3, "h": 5},
    "B": {"g": 4, "h": 2},
    "C": {"g": 2, "h": 6}
}

for location in locations:

    g = locations[location]["g"]
    h = locations[location]["h"]
    f = g + h
    print(location + ": f =", f)

best = "A"

for location in locations:
    if locations[location]["g"] + locations[location]["h"] < locations[best]["g"] + locations[best]["h"]:
        best = location

print("A* will select", best)