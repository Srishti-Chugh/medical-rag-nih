from rag_engine import embed_query, retrieve_similar_cases, generate_report

# 1. User inputs
image_path = input("Enter path to chest X-ray image: ").strip()
age = input("Enter patient age (or press Enter if unknown): ").strip()
gender = input("Enter patient gender (M/F/Other or unknown): ").strip()
symptoms = input("Enter symptoms (comma-separated, or empty): ").strip()
query = input("Enter your medical question: ").strip()

# 2. Prepare default values
if age == "":
    age = "unknown"
if gender == "":
    gender = "unknown"
if symptoms == "":
    symptoms = "none"

# 3. Embed query (WITH IMAGE)
query_vec = embed_query(
    text=query,
    age=age,
    gender=gender,
    symptoms=symptoms,
    image_path=image_path
)

# 4. Retrieve similar cases
print("\nSearching similar cases...")
results = retrieve_similar_cases(query_vec, k=5)

print("\nTop retrieved cases:")
for r in results:
    print(r)

# 5. Generate final report
print("\nGenerating medical report using LLM...\n")
user_details = {
    "query": query,
    "age": age,
    "gender": gender,
    "symptoms": symptoms
}

report = generate_report(user_details, results)
print(report)
