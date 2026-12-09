students = {
    "Ammad": (20, 3.8),
    "Ahmed": (21, 3.2),
    "Farhan": (19, 3.9),
    "Sameer": (22, 3.5)
}
age, gpa = students["Ammad"]
print(f"Ammad's Age: {age}, GPA: {gpa}")

students["Ahmed"] = (students["Ahmed"][0], 3.6)
print("Updated Ahmed:", students["Ahmed"])

students["Waleed"] = (20, 3.7)
print("After adding Waleed:", students)

del students["Farhan"]
print("Final Dictionary:", students)
