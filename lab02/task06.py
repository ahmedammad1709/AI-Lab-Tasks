subjects = {
    "Math": {"Ammad", "Ahmed", "Farhan"},
    "Science": {"Ahmed", "Farhan", "Sameer"}
}
subjects["Math"].add("Waleed")
print("Math after adding Waleed:", subjects["Math"])

subjects["Science"].remove("Sameer")
print("Science after removing Sameer:", subjects["Science"])

bothSubjects = subjects["Math"] & subjects["Science"]
print("Students in both Math and Science:", bothSubjects)

all_students = set().union(*subjects.values())
print("All unique students across subjects:", all_students)
