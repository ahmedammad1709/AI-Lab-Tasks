numbers = (10, 20, 30, 40)
try:
    numbers[1] = 25
except TypeError as e:
    print(f"Error caught: {e}")

numbers_list = list(numbers)
numbers_list[1] = 25
new_numbers = tuple(numbers_list)

print("New Tuple:", new_numbers)
