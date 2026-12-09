print("Keywords : hello, how are you, what is AI, bye")
message = input("You : ").lower()
if message == "hello":
  print("Hello!, how can i help you ")
elif message == "how are you":
  print("I am Fine! what about you")
elif message == "what is AI":
  print("AI stands for Artificial Intelligence, enabling computers to think and learn.")
elif message == "bye":
  print("Good Bye, Have a Nice day !")
else :
  print("Plz choose Input from the Keywords above")
