students = [
    ["Ammad", 20, 3.8],
    ["Ahmed", 21, 3.2],
    ["Farhan", 19, 3.9],
    ["Sameer", 22, 3.5]
]
print("Second student details:", students[1])
students.sort(key=lambda x: x[2], reverse=True)
print("Sorted by GPA (descending):", students)

students.append(["Waleed", 20, 3.6])
print("Updated list:", students)
