print("1. Action")
print("2. Comedy")
print("3. Science Fiction")
print("4. Animation\n")

choice = input("Enter your choice: ")

if choice == "1":
    print("Recommendation: You may enjoy Inception.")
elif choice == "2":
    print("Recommendation: You may enjoy The Hangover.")
elif choice == "3":
    print("Recommendation: You may enjoy Interstellar.")
elif choice == "4":
    print("Recommendation: You may enjoy Spirited Away.")
else:
    print("Invalid choice! Please select a number from 1 to 4.")
