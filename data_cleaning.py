# ==========================================
# Maternal and Child Health Dataset: Data Cleaning Pipeline
# ==========================================

import pandas as pd
import numpy as np
import re

# ==========================================
# 1. Load Raw Dataset
# ==========================================

# Load scraped or collected dataset
df = pd.read_csv("maternal_and_child_health_raw.csv")

print("Initial Dataset Preview:")
print(df.head())

print("\nDataset Information:")
print(df.info())


# ==========================================
# 2. Handle Missing Values
# ==========================================

# Columns expected to contain categorical/text data
categorical_cols = [
    'Category',
    'Question_EN',
    'Answer_EN',
    'Lang_Code',
    'Age_Group',
    'Source_Name',
    'Source_URL',
    'Region_Note'
]

# Fill missing categorical values using mode
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

# Convert Date column safely
df['Date_Collected'] = pd.to_datetime(
    df['Date_Collected'],
    errors='coerce'
)

# Replace missing dates with current timestamp
df['Date_Collected'] = df['Date_Collected'].fillna(
    pd.Timestamp.today()
)


# ==========================================
# 3. Remove Duplicate Records
# ==========================================

before = len(df)
df = df.drop_duplicates()
after = len(df)

print(f"\nDuplicates Removed: {before - after}")


# ==========================================
# 4. Standardize Column Names
# ==========================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("\nStandardized Columns:")
print(df.columns)


# ==========================================
# 5. Clean Text Fields
# ==========================================

text_columns = [
    'category',
    'question_en',
    'answer_en',
    'lang_code',
    'age_group',
    'source_name',
    'source_url',
    'region_note'
]

def clean_text(value):
    value = str(value)
    value = value.strip()
    value = re.sub(r'\s+', ' ', value)
    value = re.sub(r'[^a-zA-Z0-9\s:/.-]', '', value)
    return value

for col in text_columns:
    if col in df.columns:
        df[col] = df[col].apply(clean_text)


# ==========================================
# 6. Normalize Category Labels
# ==========================================

df['category'] = df['category'].str.title()

allowed_categories = [
    "Antenatal Care",
    "Postnatal Care",
    "Nutrition",
    "Immunization",
    "Newborn Care",
    "Family Planning",
    "Danger Signs",
    "Delivery",
    "Health Education"
]

invalid_categories = df[~df['category'].isin(allowed_categories)]

print("\nInvalid Categories Found:")
print(invalid_categories[['id', 'category']])


# ==========================================
# 7. Validate Language Codes
# ==========================================

df['lang_code'] = df['lang_code'].str.upper()

valid_languages = ["EN"]

invalid_lang = df[~df['lang_code'].isin(valid_languages)]

print("\nInvalid Language Codes:")
print(invalid_lang[['id', 'lang_code']])


# ==========================================
# 8. Normalization (Optional for Modeling)
# ==========================================

if df['id'].max() != df['id'].min():
    df['id_normalized'] = (
        df['id'] - df['id'].min()
    ) / (
        df['id'].max() - df['id'].min()
    )
else:
    df['id_normalized'] = 0


# ==========================================
# 9. Final Dataset Validation
# ==========================================

print("\nFinal Missing Values:")
print(df.isnull().sum())

print("\nFinal Dataset Shape:")
print(df.shape)


# ==========================================
# Save Cleaned Dataset
# ==========================================

output_file = "maternal_and_child_health_cleaned.csv"

df.to_csv(output_file, index=False)

print(f"\n Cleaned dataset saved as: {output_file}")


# ==========================================
# 11. Preview Final Dataset
# ==========================================

print("\nCleaned Dataset Preview:")
print(df.head())
