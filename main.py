
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI



BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY missing. Check your .env file."
    )

# OpenRouter client
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)


MODEL = "openrouter/free"
VALID_CATEGORIES = [
    "Billing",
    "Technical",
    "Account"
]



def load_prompt(version):

    prompt_file = (
        BASE_DIR / "prompts" /
        f"classifier_{version}.txt"
    )

    if not prompt_file.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {prompt_file}"
        )

    with open(prompt_file, "r", encoding="utf-8") as file:
        return file.read()




def load_golden():

    golden_file = BASE_DIR / "golden.jsonl"

    test_cases = []

    with open(golden_file, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if line.strip():

                item = json.loads(line)

                if (
                    "ticket" not in item
                    or "category" not in item
                ):
                    raise ValueError(
                        f"Invalid dataset line {line_number}"
                    )

                if item["category"] not in VALID_CATEGORIES:
                    raise ValueError(
                        f"Invalid category on line {line_number}"
                    )

                test_cases.append(item)

    if len(test_cases) != 12:
        raise ValueError(
            f"Expected 12 tickets, found {len(test_cases)}"
        )

    return test_cases




def classify_ticket(prompt, ticket, version):

    response = client.chat.completions.create(

        model=MODEL,

        temperature=0,

        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": ticket
            }
        ]
    )

    result = response.choices[0].message.content

    if not result:
        return "Invalid"

    result = result.strip()

    # Parse v2 JSON response
    if version == "v2":

        try:

            result = result.replace(
                "```json", ""
            ).replace("```", "").strip()

            data = json.loads(result)

            category = data.get("category", "")

        except (json.JSONDecodeError, AttributeError):
            return "Invalid"

    else:

        category = result

    
    for valid in VALID_CATEGORIES:

        if category.strip().lower() == valid.lower():
            return valid

    return "Invalid"




def run_eval(version):

    print("\n================================")
    print(f" EVALUATING {version.upper()}")
    print("================================")

    prompt = load_prompt(version)

    test_cases = load_golden()

    correct = 0
    total = len(test_cases)

    for index, test in enumerate(test_cases, start=1):

        ticket = test["ticket"]

        expected = test["category"]

        predicted = classify_ticket(
            prompt,
            ticket,
            version
        )

        if predicted == expected:

            correct += 1

            status = "PASS"

        else:

            status = "FAIL"

        print(f"\nTest {index}: {status}")

        print("Ticket:", ticket)

        print("Expected:", expected)

        print("Predicted:", predicted)

    accuracy = (correct / total) * 100

    print("\n---------- RESULTS ----------")

    print(f"Correct: {correct}/{total}")

    print(f"Accuracy: {accuracy:.2f}%")

    return correct, total, accuracy




if __name__ == "__main__":

    v1_correct, total, v1_accuracy = run_eval("v1")

    v2_correct, _, v2_accuracy = run_eval("v2")

    difference = v2_accuracy - v1_accuracy

    print("\n================================")
    print(" FINAL COMPARISON")
    print("================================")

    print(
        f"V1: {v1_correct}/{total} "
        f"({v1_accuracy:.2f}%)"
    )

    print(
        f"V2: {v2_correct}/{total} "
        f"({v2_accuracy:.2f}%)"
    )

    print(
        f"Accuracy Difference: "
        f"{difference:+.2f} percentage points"
    )

    if difference > 0:

        print("V2 performs better than V1.")

    elif difference < 0:

        print("V1 performs better than V2.")

    else:

        print("Both prompts have equal accuracy.")
