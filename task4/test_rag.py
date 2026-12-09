
import requests
import time
import json

API_URL = "http://127.0.0.1:8000"

TEST_CASES = [
    # Six answerable questions - customize using your PDF
    {
        "question": "What is the product name?",
        "answerable": True
    },
    {
        "question": "What are the main product features?",
        "answerable": True
    },
    {
        "question": "What are the installation instructions?",
        "answerable": True
    },
    {
        "question": "How should the product be maintained?",
        "answerable": True
    },
    {
        "question": "What safety precautions are mentioned?",
        "answerable": True
    },
    {
        "question": "What is the troubleshooting procedure?",
        "answerable": True
    },

    # Four unanswerable questions
    {
        "question": "What is the CEO's home address?",
        "answerable": False
    },
    {
        "question": "What will the product price be in 2035?",
        "answerable": False
    },
    {
        "question": "What is the owner's personal bank balance?",
        "answerable": False
    },
    {
        "question": "What is the weather on Mars today?",
        "answerable": False
    }
]


def run_tests():

    results = []

    for index, test in enumerate(TEST_CASES, 1):

        start = time.time()

        try:
            response = requests.post(
                f"{API_URL}/ask",
                json={
                    "question": test["question"]
                },
                timeout=120
            )

            response.raise_for_status()

            data = response.json()

            elapsed = round(
                time.time() - start, 2
            )

            answer = data.get("answer", "")

            if test["answerable"]:
                passed = (
                    answer.strip() != "I don't know."
                    and len(data.get("sources", [])) > 0
                )
            else:
                passed = (
                    answer.strip() == "I don't know."
                    and len(data.get("sources", [])) == 0
                )

            result = {
                "test": index,
                "question": test["question"],
                "expected": (
                    "Answer from manual"
                    if test["answerable"]
                    else "I don't know."
                ),
                "actual": answer,
                "sources": data.get("sources", []),
                "time_seconds": elapsed,
                "status": "PASS" if passed else "FAIL"
            }

        except Exception as error:

            result = {
                "test": index,
                "question": test["question"],
                "status": "ERROR",
                "error": str(error)
            }

        results.append(result)

        print(json.dumps(result, indent=2))

    passed = sum(
        1 for item in results
        if item.get("status") == "PASS"
    )

    print("\n========== TEST SUMMARY ==========")
    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(results) - passed}")

    with open(
        "test_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=2)

    print("Results saved to test_results.json")


if __name__ == "__main__":
    run_tests()
