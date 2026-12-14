## Iris Flower Classification

Ever wondered if a computer can tell different flowers apart just by looking at their measurements? That’s what this project does. It uses a machine learning model (logistic regression) to figure out whether an Iris flower is an Iris-setosa, Iris-versicolor, or Iris-virginica.
To make its guess, the model just looks at four basic measurements:
• How long and wide the sepal is
• How long and wide the petal is

*Getting Started*

Want to try it out? Just install the needed libraries and run the script:
powershell
python Task_1.py
Use code with caution.
What’s actually happening when you run this:
The script takes the flower dataset and holds back 20% of it as a final exam, using the other 80% to teach the model. It evens out the measurements so no single number throws off the math, and then shows you a report card on how well it performed.
Want to tweak it? You can pass --data to test your own CSV file, or --test-size if you want to change how much data gets held back for testing.

*How the Grading Works (The Basics)*

If you're new to machine learning, here is a plain-English breakdown of the results you'll see:
• Classification: Basically sorting things into buckets. The model studies past examples to learn the patterns, then tries to sort new flowers it hasn't seen before.
• Accuracy: The overall grade—how many flowers did the model get right out of the total?
• Precision: When the model claims a flower is a Setosa, how often is it actually telling the truth?
• Recall: Out of all the real Setosas hiding in the test batch, how many did the model successfully catch?
• F1 Score: A combined score that balances precision and recall so you get the full picture in one number.

## Task 2: Unemployment in India

This project looks at unemployment in India using the supplied monthly CSV file.
The Python script studies the data, compares unemployment across months and
regions, and creates charts to make the changes easier to see.

One clear change is the sharp rise in unemployment during April and May 2020,
followed by a drop in June. This happened during the COVID-19 lockdown period.
The data also shows differences between rural and urban areas.

## A note about the results

The data covers May 2019 to June 2020, so it is too short to confirm a repeating
seasonal pattern. The reported averages are not population-weighted, and the
analysis shows trends rather than proving what caused them.
