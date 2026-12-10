
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sqlite3

st.set_page_config(page_title="Student Performance Analytics", layout="wide")


st.title("STUDENT PERFORMANCE ANALYTICS AND MANAGEMENT SYSTEM")

df = pd.read_csv("C:/Users/SUSAN/OneDrive/Desktop/2MCA/Python/Python_practice/Student_Dashboard/StudentPerformanceFactors.csv")

st.header("1. Dataset Analysis")

st.subheader("First 10 Records")
st.dataframe(df.head(10), use_container_width=True)

st.info(f"Total Records: {df.shape[0]} | Total Columns: {df.shape[1]} | Dataset Size: {df.size}")

st.subheader("Missing Values")
st.dataframe(df.isnull().sum().rename("Missing Values"))

for col in df.columns:
    if df[col].isnull().sum() > 0:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            mode = df[col].mode()
            df[col] = df[col].fillna(mode[0] if not mode.empty else "Unknown")

st.success("Missing values handled successfully")

df["study_efficiency"] = np.where(
    df["Hours_Studied"] > 0,
    df["Exam_Score"] / df["Hours_Studied"],
    0
)

df["performance_category"] = np.select(
    [
        df["Exam_Score"] >= 80,
        df["Exam_Score"].between(60, 79),
        df["Exam_Score"] < 60
    ],
    [
        "Excellent",
        "Good",
        "Needs Improvement"
    ],
    default="Unknown"
)

exam_scores = df["Exam_Score"].to_numpy()
study_hours = df["Hours_Studied"].to_numpy()

mean_score = np.mean(exam_scores)
median_score = np.median(exam_scores)
std_score = np.std(exam_scores)
min_hours = np.min(study_hours)
max_hours = np.max(study_hours)
above_80 = np.sum(exam_scores > 80)

st.subheader("Statistical Analysis Using NumPy")

col1, col2, col3 = st.columns(3)
col1.metric("Mean Exam Score", round(mean_score, 2))
col2.metric("Median Exam Score", round(median_score, 2))
col3.metric("Standard Deviation", round(std_score, 2))

col4, col5, col6 = st.columns(3)
col4.metric("Minimum Study Hours", min_hours)
col5.metric("Maximum Study Hours", max_hours)
col6.metric("Students Scoring Above 80", int(above_80))

st.subheader("Updated Dataset")
st.dataframe(df.head(10), use_container_width=True)

st.divider()

st.header("2. Data Exploration and Visualization")

st.sidebar.header("Student Filters")

gender_options = sorted(df["Gender"].dropna().unique().tolist())
parental_options = sorted(df["Parental_Involvement"].dropna().unique().tolist())
resource_options = sorted(df["Access_to_Resources"].dropna().unique().tolist())
motivation_options = sorted(df["Motivation_Level"].dropna().unique().tolist())

gender = st.sidebar.multiselect("Select Gender", gender_options, default=gender_options)
parental = st.sidebar.multiselect("Parental Involvement", parental_options, default=parental_options)
resources = st.sidebar.multiselect("Access to Resources", resource_options, default=resource_options)
motivation = st.sidebar.multiselect("Motivation Level", motivation_options, default=motivation_options)

filtered_df = df[
    (df["Gender"].isin(gender)) &
    (df["Parental_Involvement"].isin(parental)) &
    (df["Access_to_Resources"].isin(resources)) &
    (df["Motivation_Level"].isin(motivation))
]

st.subheader("Overall Student Statistics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Students", len(filtered_df))
col2.metric("Average Exam Score", round(filtered_df["Exam_Score"].mean(), 2) if not filtered_df.empty else 0)
col3.metric("Average Attendance", round(filtered_df["Attendance"].mean(), 2) if not filtered_df.empty else 0)
col4.metric("Average Study Hours", round(filtered_df["Hours_Studied"].mean(), 2) if not filtered_df.empty else 0)

st.subheader("Filtered Student Records")
st.dataframe(filtered_df, use_container_width=True)


if not filtered_df.empty:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Exam Score by Gender")

        gender_scores = filtered_df.groupby("Gender")["Exam_Score"].mean()
        fig, ax = plt.subplots(figsize=(5, 3))
        bars = ax.bar(
            gender_scores.index,
            gender_scores.values,
            label="Average Exam Score",
            edgecolor="black",
            color=["#8afbff", "#ffbf87", "#2ca02c", "#d62728"][:len(gender_scores)]
        )

        ax.set_xlabel("Gender")
        ax.set_ylabel("Average Exam Score")
        ax.set_title("Average Exam Score by Gender")
        ax.legend()
        ax.bar_label(bars, fmt="%.1f")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        st.subheader("Performance Category Distribution")

        category_counts = filtered_df["performance_category"].value_counts()

        fig, ax = plt.subplots(figsize=(5, 3))
        wedges, texts, autotexts = ax.pie(
            category_counts,
            labels=None,
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.7,
            colors=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"][:len(category_counts)]
        )

        ax.legend(
            wedges,
            [f"{name} ({value})" for name, value in category_counts.items()],
            title="Performance Category",
            loc="center left",
            bbox_to_anchor=(1, 0.5),
            fontsize=8
        )

        ax.set_title("Performance Category Distribution")
        ax.axis("equal")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Exam Score Distribution")

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(
            filtered_df["Exam_Score"],
            bins=10,
            edgecolor="black",
            label="Students",
            color="#ffa3f4"
        )

        ax.set_xlabel("Exam Score")
        ax.set_ylabel("Number of Students")
        ax.set_title("Distribution of Exam Scores")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:
        st.subheader("Study Hours vs Exam Scores")

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.scatter(
            filtered_df["Hours_Studied"],
            filtered_df["Exam_Score"],
            label="Students",
            alpha=0.7,
            color="#fcff39",
            edgecolor="black"
        )

        ax.set_xlabel("Hours Studied")
        ax.set_ylabel("Exam Score")
        ax.set_title("Study Hours and Exam Performance")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

else:
    st.warning("No students found for the selected filters.")

st.subheader("Download Filtered Student Data")

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Data as CSV",
    data=csv,
    file_name="filtered_student_performance.csv",
    mime="text/csv"
)

st.divider()

st.header("3. Database Programming and GUI")

conn = sqlite3.connect("student_performance.db")
cursor = conn.cursor()

db_columns = []

for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        db_columns.append(f'"{col}" REAL')
    else:
        db_columns.append(f'"{col}" TEXT')

if "Age" not in df.columns:
    db_columns.append('"Age" INTEGER')

cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS student_data (
        student_id INTEGER PRIMARY KEY AUTOINCREMENT,
        {", ".join(db_columns)}
    )
""")

cursor.execute("PRAGMA table_info(student_data)")
existing_columns = [row[1] for row in cursor.fetchall()]

if "student_id" not in existing_columns:
    st.error("The existing database has an old structure. Close the app, delete student_performance.db, and run the app again.")
    conn.close()
    st.stop()

if "Age" not in existing_columns:
    cursor.execute("ALTER TABLE student_data ADD COLUMN Age INTEGER")
    existing_columns.append("Age")

for col in df.columns:
    if col not in existing_columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            cursor.execute(f'ALTER TABLE student_data ADD COLUMN "{col}" REAL')
        else:
            cursor.execute(f'ALTER TABLE student_data ADD COLUMN "{col}" TEXT')

conn.commit()

cursor.execute("SELECT COUNT(*) FROM student_data")

if cursor.fetchone()[0] == 0:
    column_names = ", ".join(f'"{col}"' for col in df.columns)
    placeholders = ", ".join(["?"] * len(df.columns))
    insert_df = df.astype(object).where(pd.notna(df), None)

    cursor.executemany(
        f"INSERT INTO student_data ({column_names}) VALUES ({placeholders})",
        insert_df.itertuples(index=False, name=None)
    )
    conn.commit()

st.success("SQLite database connected successfully.")

st.header("4. CRUD Operations")

st.subheader("A. Create Student")

with st.form("create_student"):
    new_gender = st.selectbox("Gender", gender_options)
    new_age = st.number_input("Age", min_value=1, max_value=100, value=18)
    new_hours = st.number_input("Hours Studied", min_value=0, max_value=24, value=5)
    new_attendance = st.number_input("Attendance", min_value=0, max_value=100, value=80)
    new_score = st.number_input("Exam Score", min_value=0, max_value=100, value=60)

    add = st.form_submit_button("Add Student")

    if add:
        efficiency = new_score / new_hours if new_hours > 0 else 0

        if new_score >= 80:
            category = "Excellent"
        elif new_score >= 60:
            category = "Good"
        else:
            category = "Needs Improvement"

        cursor.execute("""
            INSERT INTO student_data
            (Gender, Age, Hours_Studied, Attendance, Exam_Score,
             study_efficiency, performance_category)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            new_gender, new_age, new_hours, new_attendance,
            new_score, efficiency, category
        ))

        conn.commit()
        st.success(f"Student added successfully. Student ID: {cursor.lastrowid}")

st.subheader("B. Read Student Records")

records = pd.read_sql_query(
    "SELECT * FROM student_data ORDER BY student_id",
    conn
)

st.dataframe(records, use_container_width=True)
st.info(f"Total Students in Database: {len(records)}")

st.subheader("C. Update Student")

current_records = pd.read_sql_query("""
    SELECT student_id, Gender, Age, Hours_Studied, Attendance, Exam_Score
    FROM student_data
    ORDER BY student_id
""", conn)

st.dataframe(current_records, use_container_width=True)

student_ids = current_records["student_id"].tolist()

if student_ids:
    with st.form("update_student"):
        update_id = st.selectbox("Select Student ID to Update", student_ids)

        selected_student = current_records[
            current_records["student_id"] == update_id
        ].iloc[0]

        update_gender = st.selectbox(
            "Gender",
            gender_options,
            index=gender_options.index(selected_student["Gender"])
            if selected_student["Gender"] in gender_options else 0
        )

        update_age = st.number_input(
            "Age",
            min_value=1,
            max_value=100,
            value=int(selected_student["Age"]) if pd.notna(selected_student["Age"]) else 18
        )

        update_hours = st.number_input(
            "Hours Studied",
            min_value=0,
            max_value=24,
            value=int(selected_student["Hours_Studied"])
        )

        update_attendance = st.number_input(
            "Attendance",
            min_value=0,
            max_value=100,
            value=int(selected_student["Attendance"])
        )

        update_score = st.number_input(
            "Exam Score",
            min_value=0,
            max_value=100,
            value=int(selected_student["Exam_Score"])
        )

        update = st.form_submit_button("Update Student")

        if update:
            efficiency = update_score / update_hours if update_hours > 0 else 0

            if update_score >= 80:
                category = "Excellent"
            elif update_score >= 60:
                category = "Good"
            else:
                category = "Needs Improvement"

            cursor.execute("""
                UPDATE student_data
                SET Gender=?, Age=?, Hours_Studied=?, Attendance=?,
                    Exam_Score=?, study_efficiency=?, performance_category=?
                WHERE student_id=?
            """, (
                update_gender, update_age, update_hours, update_attendance,
                update_score, efficiency, category, update_id
            ))

            conn.commit()
            st.success(f"Student ID {update_id} updated successfully.")
else:
    st.info("No student records available to update.")

st.subheader("D. Delete Student")

current_records = pd.read_sql_query("""
    SELECT student_id, Gender, Age, Hours_Studied, Attendance, Exam_Score
    FROM student_data
    ORDER BY student_id
""", conn)

st.dataframe(current_records, use_container_width=True)

student_ids = current_records["student_id"].tolist()

if student_ids:
    with st.form("delete_student"):
        delete_id = st.selectbox("Select Student ID to Delete", student_ids)
        delete = st.form_submit_button("Delete Student")

        if delete:
            cursor.execute(
                "DELETE FROM student_data WHERE student_id=?",
                (delete_id,)
            )

            conn.commit()
            st.success(f"Student ID {delete_id} deleted successfully.")
else:
    st.info("No student records available to delete.")

st.header("5. Search Student Records")

with st.form("search_student"):
    search_id = st.number_input("Enter Student ID", min_value=1, step=1)
    search = st.form_submit_button("Search")

    if search:
        result = pd.read_sql_query(
            "SELECT * FROM student_data WHERE student_id=?",
            conn,
            params=(search_id,)
        )

        if not result.empty:
            st.success("Student record found.")
            st.dataframe(result, use_container_width=True)
        else:
            st.warning("Student ID not found.")

st.subheader("Latest Database Records")

updated_records = pd.read_sql_query(
    "SELECT * FROM student_data ORDER BY student_id",
    conn
)

st.dataframe(updated_records, use_container_width=True)
st.info(f"Total Records in Database: {len(updated_records)}")

st.download_button(
    "Download Database Records",
    updated_records.to_csv(index=False).encode("utf-8"),
    "student_database.csv",
    "text/csv"
)

conn.close()
