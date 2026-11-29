import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pandas as pd
from rag_pipeline import DomainRAGPipeline

doc_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../documents"))
files = [
    (fn, open(os.path.join(doc_dir, fn), "rb").read())
    for fn in sorted(os.listdir(doc_dir)) if fn.endswith(".pdf")
]

pipeline = DomainRAGPipeline(chunk_size=800, chunk_overlap=120)
stats = pipeline.ingest_pdfs(files)

test_suite = [
    ("What are the standard corporate working hours?", "Company_HR_Policy.pdf, Page 1"),
    ("How many days per week is hybrid work permitted?", "Company_HR_Policy.pdf, Page 1"),
    ("How long is the probation period for new employees?", "Company_HR_Policy.pdf, Page 1"),
    ("How many days of Paid Annual Leave and Sick Leave do employees get?", "Company_HR_Policy.pdf, Page 2"),
    ("Can unused sick leave be encashed?", "Company_HR_Policy.pdf, Page 2"),
    ("How many days in advance must leave exceeding 3 days be submitted?", "Company_HR_Policy.pdf, Page 2"),
    ("What is the maximum hotel reimbursement limit per night during business travel?", "Company_HR_Policy.pdf, Page 3"),
    ("What is the daily meal cap during outstation client visits?", "Company_HR_Policy.pdf, Page 3"),
    ("What is the minimum attendance required to appear for end-semester exams?", "University_Academic_Handbook.pdf, Page 1"),
    ("How much medical condonation is allowed for attendance?", "University_Academic_Handbook.pdf, Page 1"),
    ("What is the weightage of Continuous Internal Assessment and End-Semester Exam?", "University_Academic_Handbook.pdf, Page 2"),
    ("What is the maximum allowed Turnitin similarity index for project reports?", "University_Academic_Handbook.pdf, Page 3"),
    ("What is the minimum password length required for corporate accounts?", "IT_Security_Manual.pdf, Page 1"),
    ("How often do corporate passwords expire?", "IT_Security_Manual.pdf, Page 1"),
    ("Within how many hours must suspected phishing emails be reported?", "IT_Security_Manual.pdf, Page 2"),
    ("Who is the company CEO?", "Not available"),
    ("What is the cafeteria menu on Fridays?", "Not available")
]

rows = []
for q, expected_src in test_suite:
    t0 = time.time()
    res = pipeline.ask(q, top_k=3)
    elapsed_ms = round((time.time() - t0) * 1000, 1)
    if res["refused"]:
        retrieved_src = "Not available"
    else:
        top = res["sources"][0]
        retrieved_src = f"{top['source']}, Page {top['page']}"
    passed = (retrieved_src == expected_src)
    rows.append({
        "question": q,
        "expected_source": expected_src,
        "retrieved_source": retrieved_src,
        "response_time_ms": elapsed_ms,
        "grounded_answer_preview": res["answer"][:110].replace("\n", " ") + ("..." if len(res["answer"]) > 110 else ""),
        "correct": "PASS" if passed else "FAIL"
    })

df = pd.DataFrame(rows)
out_csv = os.path.join(os.path.dirname(__file__), "test_questions.csv")
df.to_csv(out_csv, index=False)
print(f"INDEX_STATS: {stats}")
print(df[["question", "expected_source", "retrieved_source", "correct"]].to_string(index=False))
