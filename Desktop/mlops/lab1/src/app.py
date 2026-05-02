import os

def main():
    student_name = os.environ.get("STUDENT_NAME", "Unknown Student")
    print("========================================")
    print("Message: Hello MLOps!")
    print(f"Brought to you by: {student_name}")
    print("========================================")

if __name__ == "__main__":
    main()
