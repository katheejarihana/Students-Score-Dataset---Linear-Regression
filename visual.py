import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/workspaces/Students-Score-Dataset---Linear-Regression/Student-Score-Predictor/Data/student_scores.csv")

plt.scatter(df["Hours"], df["Scores"])

plt.xlabel("Study Hours")

plt.ylabel("Exam Score")

plt.title("Study Hours vs Score")

plt.show()