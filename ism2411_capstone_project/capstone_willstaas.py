

#ISM2411 Capstone — capstone_it_helpdesk Analysis
#Author: William Staas
#Date:   12-6-26


#AI disclosure
#AI was used following the guidelines of assisting in the syntax of pandas and matplotlib, as well as correcting errors in grammar and spelling via grammarly for the paper section.




#Business Questions
#Which ticket types take longest, and which miss their deadline most?
#Which support channel has the happiest clients?
#Which day of the week is busiest, and did anything unusual happen in the fall?







import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/capstone_it_helpdesk.csv")  
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
#M13 Load
# 1. The dataset contains 5,000 rows and 9 columns.
# 2. Opened Date has 27 missing values.
# 3. Channel has 120 missing values.
# 4. Satisfaction has 702 missing values.
# 5. Opened Date is stored as a string instead of a date type
# 6. Billed Amount is stored as a string instead of a numeric type. The values contain dollar signs and commas.
# 7. Category contains inconsistent spelling, capitalization, and spacing
# 8. Resolution Hours contains an unusually large maximum value of 9,999 hours.
# 9. The mean resolution time is about 18.61 hours, while the median is 4.5 hours which suggests extreme values may be affecting the average.
# 10. Resolution Hours contains zero values that may need to be investigated.

#M14

df.columns = (
    df.columns.str.lower()
    .str.strip()
    .str.replace(" ", "_")
)
# Standardize column names to lowercase names with underscores are easier to use consistently.

df = df.drop_duplicates()
# Remove exact duplicate rows because exact repeated records would count the same ticket more than once.


df = df.drop_duplicates(subset=["ticket_id"])
# Remove duplicate ticket IDs because each ticket should have one unique identifier.


df["opened_date"] = pd.to_datetime(
    df["opened_date"], errors="coerce"
)
# Clean opened_date to convert date text into a date format for time-based analysis.

# Remove rows with missing or invalid dates  tickets without a valid opening date cannot be accurately included in date-based analysis.
df = df.dropna(subset=["opened_date"])

# Fill missing channels with "Unknown" to keep tickets even when the contact method was not recorded.
df["channel"] = df["channel"].fillna("Unknown")

# Keep missing satisfaction scores because missing survey responses should not be replaced with an assumed customer rating.

# Convert billed_amount from text to numeric because dollar signs and commas prevent numeric calculations.
df["billed_amount"] = (
    df["billed_amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)
df["billed_amount"] = pd.to_numeric(
    df["billed_amount"], errors="coerce"
)
# Identify negative billing amounts because negative amounts may represent refunds or credits, so they are kept rather than automatically removed.
df["is_credit_or_refund"] = df["billed_amount"] < 0

# Standardize category formatting for consistent capitalization and spacing prevent the same category from appearing as multiple groups.
df["category"] = (
    df["category"].str.strip().str.title()
)

# Correct category spelling errors
df["category"] = df["category"].replace({
    "Netwrok": "Network",
    "Hard Ware": "Hardware"
})

# Handle impossible resolution times because 9,999 hours is likely a placeholder or data-entry error, so it should not distort resolution-time analysis.
df.loc[
    df["resolution_hours"] >= 1000,
    "resolution_hours"
] = pd.NA

# Keep zero hour resolutions because a ticket may have been resolved immediately.

print("Clean shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())


#3 Derived Columns

# Extract the day of the week from the opening date which helps identify which weekdays receive the most tickets.
df["day_of_week"] = df["opened_date"].dt.day_name()

# Extract the month from the opening date which helps identify changes in ticket volume during the fall.
df["month"] = df["opened_date"].dt.month

# Extract the year from the opening date which allows us to compare ticket activity by year.
df["year"] = df["opened_date"].dt.year

# Create a year-month column that helps track monthly ticket volume over time.
df["year_month"] = df["opened_date"].dt.to_period("M")

# Identify tickets opened during the fall (September-November) that allows us to investigate unusual fall activity.
df["is_fall"] = df["month"].isin([9, 10, 11])

# Display the new columns to confirm they were created.
print("\nDerived columns:")
print(df[[
    "opened_date",
    "day_of_week",
    "month",
    "year",
    "year_month",
    "is_fall"
]].head())

#4 Descriptive summary

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────
# Summarize the cleaned dataset before answering business questions.

# Count the total number of tickets
print("\nTotal tickets:")
print(len(df))

# Calculate average and median resolution times
print("\nAverage resolution time (hours):")
print(df["resolution_hours"].mean())

print("\nMedian resolution time (hours):")
print(df["resolution_hours"].median())

# Calculate average customer satisfaction
# Missing satisfaction ratings are excluded automatically.
print("\nAverage customer satisfaction:")
print(df["satisfaction"].mean())

# Count tickets by category
print("\nTickets by category:")
print(df["category"].value_counts())

# Count tickets by priority
print("\nTickets by priority:")
print(df["priority"].value_counts())

# Count tickets by support channel
print("\nTickets by channel:")
print(df["channel"].value_counts())

# Show the number of tickets opened during each month
print("\nTickets by month:")
print(df["year_month"].value_counts().sort_index())

# Display overall numerical statistics
print("\nSummary statistics:")
print(df.describe())


# ── 5. BUSINESS QUESTION 1 ──
# Which ticket types take the longest to resolve?



deadline_summary = (
    df.groupby("category")["is_credit_or_refund"]
    .agg(["sum", "count", "mean"])
)


deadline_summary["miss_rate_pct"] = (
    deadline_summary["mean"] * 100
)

print("\nMissed deadlines by ticket category:")
print(
    deadline_summary[
        ["sum", "count", "miss_rate_pct"]
    ].sort_values("miss_rate_pct", ascending=False)
)



avg_resolution = (
    df.groupby("category")["resolution_hours"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage resolution time by ticket category:")
print(avg_resolution)


plt.figure(figsize=(10, 6))

sns.barplot(
    x=avg_resolution.values,
    y=avg_resolution.index
)

plt.title("Average Resolution Time by Ticket Category")
plt.xlabel("Average Resolution Time (Hours)")
plt.ylabel("Ticket Category")
plt.tight_layout()

import os
os.makedirs("charts", exist_ok=True)
plt.savefig("charts/resolution_by_category.png")
plt.close()



print("QUESTION 1: Average Resolution Times")
print(avg_resolution.round(2).to_string())

print("QUESTION 1: Missed Deadline Percentages")
print(
    deadline_summary[
        ["sum", "count", "miss_rate_pct"]
    ].round(2).to_string()
)

#Security tickets had the longest average resolution time at approximately 29 hours, followed by Hardware at 23.5 hours and Network at 20 hours. In comparison, Password Reset tickets averaged less than one hour. This suggests that more complex technical issues may require additional support resources or specialized staff.



# ── 6. BUSINESS QUESTION 2 ──────────
# Which support channel has the happiest clients?

# Calculate average customer satisfaction by support channel to compare customer satisfaction across different
# methods of contacting IT support.
avg_satisfaction = (
    df.groupby("channel")["satisfaction"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage customer satisfaction by support channel:")
print(avg_satisfaction)

# Count satisfaction responses for each channel so channels with fewer responses may have less reliable averages.
satisfaction_counts = (
    df.groupby("channel")["satisfaction"].count()
)

print("\nNumber of satisfaction responses by channel:")
print(satisfaction_counts)


plt.figure(figsize=(10, 6))

sns.barplot(
    x=avg_satisfaction.values,
    y=avg_satisfaction.index
)

plt.title("Average Customer Satisfaction by Support Channel")
plt.xlabel("Average Satisfaction Rating")
plt.ylabel("Support Channel")
plt.tight_layout()


plt.savefig("charts/satisfaction_by_channel.png")
plt.close()


print("QUESTION 2: Satisfaction by Channel")
print(avg_satisfaction.round(2).to_string())

print("Number of Satisfaction Responses by Channel")
print(satisfaction_counts.to_string())
#Chat had the highest average customer satisfaction rating at approximately 4.5, compared with around 4.1 for Phone and Portal which shows that customers may prefer the convenience and responsiveness of chat support. The company could investigate what makes chat effective and apply similar practices to other support channels.


# ── 7. BUSINESS QUESTION 3 ──────────────────────────
# Which day of the week is busiest, and did anything unusual happen in the fall?

# Count the number of tickets opened on each weekday to identify which days have the highest support demand.
weekday_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

weekday_counts = (
    df["day_of_week"]
    .value_counts()
    .reindex(weekday_order, fill_value=0)
)

print("\nTickets by day of the week:")
print(weekday_counts)

print("\nBusiest day of the week:")
print(weekday_counts.idxmax(), weekday_counts.max())


plt.figure(figsize=(10, 6))

sns.barplot(
    x=weekday_counts.index,
    y=weekday_counts.values
)

plt.title("IT Helpdesk Tickets by Day of the Week")
plt.xlabel("Day of the Week")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=30)
plt.tight_layout()


plt.savefig("charts/tickets_by_weekday.png")
plt.close()


# Analyze monthly ticket volume to identify unusual increases or decreases in support demand during the fall.

monthly_counts = (
    df.groupby("year_month")
    .size()
    .sort_index()
)

print("\nMonthly ticket counts:")
print(monthly_counts)


fall_counts = df.groupby("is_fall").size()

print("\nFall vs. non-fall ticket counts:")
print(fall_counts)


plt.figure(figsize=(12, 6))

sns.lineplot(
    x=range(len(monthly_counts)),
    y=monthly_counts.values,
    marker="o"
)

plt.xticks(
    range(len(monthly_counts)),
    monthly_counts.index.astype(str),
    rotation=45
)

plt.title("Monthly IT Helpdesk Ticket Volume")
plt.xlabel("Month")
plt.ylabel("Number of Tickets")
plt.tight_layout()


plt.savefig("charts/monthly_ticket_volume.png")
plt.close()
#Monday was the busiest day for IT support, with approximately 1,045 tickets, while weekends had significantly fewer requests. The data also showed an unusual increase in support activity during the fall. September had the highest ticket volume at approximately 560 tickets, compared with about 340 in August which shows that the company may benefit from scheduling additional support staff on Mondays and during periods of increased fall demand.

print("QUESTION 3: Tickets by Weekday")
print(weekday_counts.to_string())

print("Busiest Day")
print(weekday_counts.idxmax())
print("Number of Tickets:", weekday_counts.max())

print("QUESTION 3: Tickets by Month")
print(monthly_counts.to_string())

print("Fall vs. Non-Fall Ticket Counts")
print(fall_counts.to_string())

# ── 8. SAVE CLEAN DATA ────────────────────────────────────

# Save the cleaned dataset so it can be reused later.
df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete. Clean data saved to data/clean_data.csv")

