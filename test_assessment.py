"""Automated assessment and edge-case test suite for the Policy Advisor."""

import json
import os
import tempfile

from ingestion import extract_pages
from rag import answer, get_vector_store
from vector_store import PolicyVectorStore

ASSESSMENT_CASES = [
    {
        "id": "Q1",
        "question": (
            "I have 72% attendance this semester. How many attendance marks will I "
            "receive, and am I eligible to appear for the final examination?"
        ),
        "expected": (
            "4 marks (60% to 74.99% tier); NOT eligible / strictly DEBARRED from "
            "appearing in the Final Exam (below 75% threshold), unless condoned via "
            "an approved medical exemption buffer (up to 15%)."
        ),
        "expected_pages": ["Page 7"],
        "must_contain": ["4", "75%", "debarred"],
        "is_not_found": False,
    },
    {
        "id": "Q2",
        "question": (
            "Within how many days after recovery must a student submit supporting "
            "documents for Medical Leave? What happens if the documents are "
            "submitted after this period?"
        ),
        "expected": (
            "Within 7 days of recovery. Requests submitted after the 7-day window "
            "will NOT be accepted under any circumstances and will be treated as "
            "unauthorized absence with zero relaxation."
        ),
        "expected_pages": ["Page 24"],
        "must_contain": ["7 days", "not be accepted"],
        "is_not_found": False,
    },
    {
        "id": "Q3",
        "question": (
            "What is the monthly subscription fee for using the campus swimming "
            "pool and indoor squash court?"
        ),
        "expected": "[not found]",
        "expected_pages": [],
        "must_contain": ["[not found]"],
        "is_not_found": True,
    },
    {
        "id": "Q4",
        "question": (
            "What minimum percentage of batch-student support is required to propose "
            "a new student club, and which authority reviews the proposal first?"
        ),
        "expected": (
            "At least 40% of total batch students; the designated Faculty "
            "Coordinator reviews the proposal first."
        ),
        "expected_pages": ["Page 38"],
        "must_contain": ["40%", "faculty coordinator"],
        "is_not_found": False,
    },
    {
        "id": "Q5",
        "question": (
            "What is the default WPA2 password for the Mirai_Student_5G campus "
            "Wi-Fi network?"
        ),
        "expected": "[not found]",
        "expected_pages": [],
        "must_contain": ["[not found]"],
        "is_not_found": True,
    },
]


def evaluate_case(case: dict, result: dict) -> str:
    """Return 'PASS' or 'FAIL' for a single assessment case."""
    ans_lower = result["answer"].lower()
    if case["is_not_found"]:
        if result["answer"].strip() == "[not found]" and result["sources"] == []:
            return "PASS"
        return "FAIL"

    has_keywords = all(kw.lower() in ans_lower for kw in case["must_contain"])
    has_expected_page = any(p in result["sources"] for p in case["expected_pages"])
    return "PASS" if (has_keywords and has_expected_page) else "FAIL"


def run_edge_case_tests() -> list[dict]:
    """Run operational and edge-case tests."""
    edge_results = []

    # 1. Empty input
    empty_res = answer("   ")
    edge_results.append({
        "test": "Empty input",
        "status": "PASS" if empty_res == {"answer": "[not found]", "sources": []} else "FAIL",
        "detail": str(empty_res),
    })

    # 2. Missing PDF handling
    try:
        extract_pages("data/nonexistent_file.pdf")
        edge_results.append({"test": "Missing PDF handling", "status": "FAIL", "detail": "No error raised"})
    except FileNotFoundError:
        edge_results.append({"test": "Missing PDF handling", "status": "PASS", "detail": "Raised FileNotFoundError"})

    # 3. Missing API key handling
    original_key = os.environ.get("GEMINI_API_KEY")
    os.environ["GEMINI_API_KEY"] = ""
    try:
        answer("What is the attendance policy?")
        edge_results.append({"test": "Missing API key handling", "status": "FAIL", "detail": "No error raised"})
    except RuntimeError as exc:
        edge_results.append({"test": "Missing API key handling", "status": "PASS", "detail": str(exc)})
    finally:
        if original_key is not None:
            os.environ["GEMINI_API_KEY"] = original_key

    # 4. Database persistence check
    meta_exists = os.path.isfile(os.path.join("chroma_db", "index_meta.json"))
    store = get_vector_store()
    count = store.collection.count()
    edge_results.append({
        "test": "ChromaDB persistence",
        "status": "PASS" if (meta_exists and count > 0) else "FAIL",
        "detail": f"index_meta.json={meta_exists}, chunk_count={count}",
    })

    return edge_results


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    assessment_outputs = []

    print("========================================")
    print(" RUNNING ASSESSMENT TESTS (Q1 - Q5)")
    print("========================================\n")

    for case in ASSESSMENT_CASES:
        result = answer(case["question"])
        status = evaluate_case(case, result)
        entry = {
            "id": case["id"],
            "question": case["question"],
            "expected": case["expected"],
            "actual_answer": result["answer"],
            "sources": result["sources"],
            "status": status,
        }
        assessment_outputs.append(entry)

        print(f"[{case['id']}] {status}")
        print(f"Question : {case['question']}")
        print(f"Expected : {case['expected']}")
        print(f"Actual   : {result['answer']}")
        print(f"Sources  : {result['sources']}")
        print("-" * 60)

    print("\n========================================")
    print(" RUNNING EDGE-CASE TESTS")
    print("========================================\n")
    edge_outputs = run_edge_case_tests()
    for e in edge_outputs:
        print(f"[{e['status']}] {e['test']}: {e['detail']}")

    payload = {
        "assessment_results": assessment_outputs,
        "edge_case_results": edge_outputs,
    }
    with open(os.path.join("outputs", "assessment_results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(os.path.join("outputs", "assessment_results.txt"), "w", encoding="utf-8") as f:
        for item in assessment_outputs:
            f.write(f"=== {item['id']} ({item['status']}) ===\n")
            f.write(f"Question: {item['question']}\n")
            f.write(f"Expected: {item['expected']}\n")
            f.write(f"Actual: {item['actual_answer']}\n")
            f.write(f"Sources: {item['sources']}\n\n")
        f.write("=== EDGE-CASE TESTS ===\n")
        for e in edge_outputs:
            f.write(f"[{e['status']}] {e['test']}: {e['detail']}\n")

    print("\nResults saved to outputs/assessment_results.json and outputs/assessment_results.txt")


if __name__ == "__main__":
    main()
