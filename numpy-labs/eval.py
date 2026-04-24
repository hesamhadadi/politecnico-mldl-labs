from Lab1.lab1_linear_regression import run_lab1
from Lab2.lab2_logistic_regression import run_lab2


if __name__ == "__main__":
    lab1 = run_lab1()
    lab2 = run_lab2()
    print(f"Evaluation complete | Lab1 w={lab1.weight:.4f}, b={lab1.bias:.4f} | Lab2 Acc={lab2.accuracy:.4f}")
