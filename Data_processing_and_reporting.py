import numpy as np
import pandas as pd


def load_and_clean_students() -> tuple[pd.DataFrame, dict]:
    data = [
        {"student_id": 101, "name": "Asha Rao",     "department": "CSE",  "gender": "F", "maths": 92,   "science": 88, "english": 79,   "attendance_pct": 95.0, "city": "Pune"},
        {"student_id": 102, "name": "Ravi Kumar",   "department": "ECE",  "gender": "M", "maths": 67,   "science": 72, "english": None, "attendance_pct": 81.5, "city": "Delhi"},
        {"student_id": 103, "name": "Meena Iyer",   "department": "CSE",  "gender": "F", "maths": 45,   "science": 52, "english": 58,   "attendance_pct": 60.0, "city": "Chennai"},
        {"student_id": 101, "name": "Asha Rao",     "department": "CSE",  "gender": "F", "maths": 92,   "science": 88, "english": 79,   "attendance_pct": 95.0, "city": "Pune"},
        {"student_id": 104, "name": "Sameer Khan",  "department": "MECH", "gender": "M", "maths": None, "science": 66, "english": 70,   "attendance_pct": 74.0, "city": "Delhi"},
        {"student_id": 105, "name": "Kiran Das",    "department": "CSE",  "gender": "M", "maths": 88,   "science": 91, "english": 85,   "attendance_pct": 89.0, "city": "Mumbai"},
        {"student_id": 106, "name": "Neha Singh",   "department": "CSE",  "gender": "F", "maths": 84,   "science": 79, "english": 90,   "attendance_pct": 78.5, "city": "Pune"},
        {"student_id": 107, "name": "Arjun Nair",   "department": "ECE",  "gender": "M", "maths": 32,   "science": 48, "english": 55,   "attendance_pct": 68.0, "city": "Kochi"},
        {"student_id": 108, "name": "Pooja Verma",  "department": "MECH", "gender": "F", "maths": 76,   "science": 74, "english": 69,   "attendance_pct": 82.0, "city": None},
        {"student_id": 109, "name": "Vikram Joshi", "department": "ECE",  "gender": "M", "maths": 105,  "science": 80, "english": 75,   "attendance_pct": 91.0, "city": "Mumbai"},
    ]
    df = pd.DataFrame(data)
    before = len(df)

    for col in ["maths", "science", "english"]:
        df.loc[(df[col] < 0) | (df[col] > 100), col] = np.nan

    df = df.drop_duplicates(subset=["student_id"]).reset_index(drop=True)
    for col in ["maths", "science", "english"]:
        df[col] = df[col].fillna(df[col].median())
    df["city"] = df["city"].fillna("Unknown")

    df["total"] = df[["maths", "science", "english"]].sum(axis=1)
    df["percentage"] = ((df["total"] / 300) * 100).round(2)
    df["grade"] = pd.cut(df["percentage"], bins=[0, 35, 50, 60, 70, 80, 90, 100], labels=["F", "D", "C", "B", "B+", "A", "A+"], include_lowest=True)
    df["result"] = np.where(df[["maths", "science", "english"]].min(axis=1) >= 35, "Pass", "Fail")

    summary = {"rows_before": before, "duplicates_removed": before - len(df), "rows_after": len(df)}
    return df, summary


def load_and_clean_sales() -> tuple[pd.DataFrame, dict]:
    data = [
        {"order_id": 5001, "product": "Laptop",     "category": "Electronics", "region": "North", "quantity": 3,  "unit_price": 45000.0, "order_date": "2026-01-14"},
        {"order_id": 5002, "product": "Mouse",      "category": "Electronics", "region": "South", "quantity": 15, "unit_price": 600.0,   "order_date": "2026-01-19"},
        {"order_id": 5003, "product": "Desk Chair", "category": "Furniture",   "region": "East",  "quantity": 4,  "unit_price": 7500.0,  "order_date": "2026-01-25"},
        {"order_id": 5004, "product": "Monitor",    "category": "Electronics", "region": "West",  "quantity": 5,  "unit_price": 12000.0, "order_date": "2026-02-03"},
        {"order_id": 5005, "product": "Notebook",   "category": "Stationery",  "region": "North", "quantity": 50, "unit_price": 120.0,   "order_date": "2026-02-11"},
        {"order_id": 5006, "product": "Printer",    "category": "Electronics", "region": "East",  "quantity": -2, "unit_price": 9000.0,  "order_date": "2026-03-25"},
        {"order_id": 5001, "product": "Laptop",     "category": "Electronics", "region": "North", "quantity": 3,  "unit_price": 45000.0, "order_date": "2026-01-14"},
    ]
    df = pd.DataFrame(data)
    before = len(df)

    df.loc[df["quantity"] <= 0, "quantity"] = np.nan
    df = df.drop_duplicates(subset=["order_id"]).reset_index(drop=True)
    df["quantity"] = df["quantity"].fillna(df["quantity"].median())
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    summary = {"rows_before": before, "duplicates_removed": before - len(df), "rows_after": len(df)}
    return df, summary


def show_student_report(df: pd.DataFrame) -> None:
    print("\n--- STUDENT PERFORMANCE REPORT ---")
    print(f"Total Students : {len(df)}")
    print(f"Overall Avg    : {df['percentage'].mean():.2f}%")
    print(f"Pass / Fail    : {(df['result'] == 'Pass').sum()} / {(df['result'] == 'Fail').sum()}")
    print("\nDepartment Summary:\n", df.groupby("department").agg(students=("student_id", "count"), avg_pct=("percentage", "mean")).round(2))
    print("\nTop 3 Students:\n", df.sort_values("percentage", ascending=False)[["name", "department", "percentage", "grade"]].head(3).to_string(index=False))
    print("\nAttendance Concerns (< 75%):\n", df[df["attendance_pct"] < 75][["name", "department", "attendance_pct"]].to_string(index=False))


def show_sales_report(df: pd.DataFrame) -> None:
    print("\n--- BUSINESS SALES REPORT ---")
    print(f"Total Orders   : {len(df)}")
    print(f"Total Revenue  : {df['revenue'].sum():,.2f}")
    print("\nRevenue by Region:\n", df.groupby("region")["revenue"].sum().round(2))
    print("\nRevenue Pivot (Region x Category):\n", pd.pivot_table(df, values="revenue", index="region", columns="category", aggfunc="sum", fill_value=0))


def show_numpy_stats(df: pd.DataFrame) -> None:
    marks = df[["maths", "science", "english"]].to_numpy(dtype=float)
    print("\n--- NUMPY MARKS ANALYSIS ---")
    print("Array Shape      :", marks.shape)
    print("Subject Averages :", np.round(np.mean(marks, axis=0), 2))
    print("25/50/75th Pct   :", np.round(np.percentile(marks, [25, 50, 75]), 2))
    print("Failing Scores   :", marks[marks < 35])


def filter_by_department(df: pd.DataFrame) -> None:
    depts = sorted(df["department"].unique())
    choice = input(f"Enter department {depts}: ").strip().upper()
    filtered = df[df["department"] == choice]
    if filtered.empty:
        print("No matching records found.")
    else:
        print(filtered[["student_id", "name", "maths", "science", "english", "percentage", "grade"]].to_string(index=False))


def main() -> None:
    students_df, student_summary = load_and_clean_students()
    sales_df, sales_summary = load_and_clean_sales()

    while True:
        print("\n=== DATA PROCESSING & REPORTING MENU ===")
        print("1. Student Performance Report")
        print("2. Business Sales Report")
        print("3. NumPy Marks Analysis")
        print("4. Filter Students by Department")
        print("5. Data Quality Summary")
        print("6. Exit")

        choice = input("What type of data do you want to see (1-6)? ").strip()

        if choice == "1":
            show_student_report(students_df)
        elif choice == "2":
            show_sales_report(sales_df)
        elif choice == "3":
            show_numpy_stats(students_df)
        elif choice == "4":
            filter_by_department(students_df)
        elif choice == "5":
            print("\nStudents Cleaning Summary:", student_summary)
            print("Sales Cleaning Summary   :", sales_summary)
        elif choice == "6":
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Please enter a number from 1 to 6.")


if __name__ == "__main__":
    main()