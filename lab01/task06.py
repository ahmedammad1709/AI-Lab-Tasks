import random
target_number = random.randint(1, 10)
guess = int(input("Guess a number between 1 and 10: "))

while guess != target_number:
    if guess < target_number:
        print("Too low! Try again.\n")
    else:
        print("Too high! Try again.\n")

    guess = int(input("Guess a number: "))

print("Correct! You guessed the number.")
