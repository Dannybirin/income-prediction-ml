import joblib
import pandas as pd

model = joblib.load("income_classifier.pkl")
preprocessor = joblib.load("preprocessor.pkl")


person_A = {
    "age": 31,
    "workclass": "Private",
    "fnlwgt": 45781,
    "education": "Masters",
    "education-num": 14,
    "marital-status": "Never-married",
    "occupation": "Prof-specialty",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Female",
    "capital-gain": 14084,
    "capital-loss": 0,
    "hours-per-week": 50,
    "native-country": "United-States"
}

##Person A is the person in the 10th row in the CSV, they are chosen to show a correct prediction of the >50k income

person_B = {
    "age": 25,
    "workclass": "Private",
    "fnlwgt": 289980,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Never-married",
    "occupation": "Handlers-cleaners",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 35,
    "native-country": "United-States"
}

##Person B is the person in the 43rd row in the CSV, they showcase a correct prediction of the <= 50k income

person_C = {
    "age": 40,
    "workclass": "Private",
    "fnlwgt": 193524,
    "education": "Doctorate",
    "education-num": 16,
    "marital-status": "Married-civ-spouse",
    "occupation": "Prof-specialty",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 60,
    "native-country": "United-States"
}

##Person C is the person in the 21st row in the CSV, they showcase an incorrect prediction of the >50k income
##After more testing with the demo we found out capital gain was a HUGE indicator on whether the model predicts more or less than 50k income




def run_person(p, label):
    df = pd.DataFrame([p])
    pred = model.predict(preprocessor.transform(df))[0].strip()
    print(f"\n--- Demo Person {label} ---")
    print("Model prediction:", pred)
    print("---------------------------\n")

print("\nDemo Options:")
print("1. Show Person A (true >50K, model correct)")
print("2. Show Person B (true <=50K, model correct)")
print("3. Show Person C (true <=50K, model WRONG)")
print("4. Enter your own person")

choice = input("\nChoose option (1-4): ")

if choice == "1":
    run_person(person_A, "A")
    exit()

elif choice == "2":
    run_person(person_B, "B")
    exit()

elif choice == "3":
    run_person(person_C, "C")
    exit()

print("\n--- Your Custom Input ---\n")


workclass_options = [
    "Private", "Self-emp-not-inc", "Self-emp-inc",
    "Federal-gov", "Local-gov", "State-gov",
    "Without-pay", "Never-worked"
]

education_options = {
    "Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4,
    "9th": 5, "10th": 6, "11th": 7, "12th": 8,
    "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11, "Assoc-acdm": 12,
    "Bachelors": 13, "Masters": 14, "Prof-school": 15, "Doctorate": 16
}

marital_options = [
    "Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"
]

occupation_options = [
    "Tech-support",
    "Craft-repair",
    "Other-service",
    "Sales",
    "Exec-managerial",
    "Prof-specialty",
    "Handlers-cleaners",
    "Machine-op-inspct",
    "Adm-clerical",
    "Farming-fishing",
    "Transport-moving",
    "Priv-house-serv",
    "Protective-serv",
    "Armed-Forces"
]


relationship_options = [
    "Husband", "Wife", "Own-child", "Not-in-family", "Unmarried"
]

race_options = [
    "White", "Black", "Asian-Pac-Islander",
    "Amer-Indian-Eskimo", "Other"
]

sex_options = ["Male", "Female"]

country_options = [
    "United-States", "Mexico", "Philippines",
    "Germany", "Canada", "India", "China",
    "England", "Italy", "Japan", "Other"
]

age = int(input("Age: "))

print("\nWorkclass options:")
for i, w in enumerate(workclass_options, 1):
    print(f"{i}. {w}")
workclass = workclass_options[int(input("Choose number: ")) - 1]

print("\nEducation options:")
edu_list = list(education_options.keys())
for i, e in enumerate(edu_list, 1):
    print(f"{i}. {e}")
education_choice = int(input("Choose number: "))
education = edu_list[education_choice - 1]
education_num = education_options[education]

print("\nMarital status options:")
for i, m in enumerate(marital_options, 1):
    print(f"{i}. {m}")
marital_status = marital_options[int(input("Choose number: ")) - 1]

print("\nOccupation options:")
for i, o in enumerate(occupation_options, 1):
    print(f"{i}. {o}")
occupation = occupation_options[int(input("Choose number: ")) - 1]

print("\nRelationship options:")
for i, r in enumerate(relationship_options, 1):
    print(f"{i}. {r}")
relationship = relationship_options[int(input("Choose number: ")) - 1]

print("\nRace options:")
for i, r in enumerate(race_options, 1):
    print(f"{i}. {r}")
race = race_options[int(input("Choose number: ")) - 1]

print("\nSex options:")
for i, s in enumerate(sex_options, 1):
    print(f"{i}. {s}")
sex = sex_options[int(input("Choose number: ")) - 1]

capital_gain = int(input("\nCapital gain: "))
capital_loss = int(input("Capital loss: "))
hours_week = int(input("Hours per week: "))

print("\nNative country options:")
for i, c in enumerate(country_options, 1):
    print(f"{i}. {c}")
country = country_options[int(input("Choose number: ")) - 1]


person = pd.DataFrame([{
    "age": age,
    "workclass": workclass,
    "fnlwgt": 200000,
    "education": education,
    "education-num": education_num,
    "marital-status": marital_status,
    "occupation": occupation,
    "relationship": relationship,
    "race": race,
    "sex": sex,
    "capital-gain": capital_gain,
    "capital-loss": capital_loss,
    "hours-per-week": hours_week,
    "native-country": country
}])


X = preprocessor.transform(person)
pred = model.predict(X)[0].strip()

print("\n====================================")
print("           Prediction Result")
print("====================================")

if pred == "<=50K":
    print("\n Estimated Income:  <= $50,000 per year")
else:
    print("\n Estimated Income:  >  $50,000 per year")

print("====================================\n")




