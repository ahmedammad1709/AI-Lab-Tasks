marks = float(input("Enter your marks: "))

if marks >= 80:
    prediction = "Excellent"
elif marks >= 70:
    prediction = "Good"
elif marks >= 60:
    prediction = "Average"
elif marks >= 50:
    prediction = "Needs Improvement"
else:
    prediction = "At Risk"

print(f"Predicted Performance: {prediction}")
