
import os
import json
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError, ConfigDict



BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY missing. Check your .env file.")


client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

MODEL = "openrouter/free"


class TicketInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_name: str
    product: str
    issue_type: str
    urgency: int = Field(ge=1, le=5)
    summary: str



tickets = [
    """
    Customer: John Smith
    Product: Laptop
    Issue: Laptop screen is completely black.
    This is urgent because he cannot work.
    """,

    """
    Customer: Mary Johnson
    Product: Mobile App
    Issue: The app crashes whenever she opens it.
    """,

    """
    Customer: David Brown
    Product: Online Store
    Issue: He was charged twice for one order.
    """,

    """
    Customer: Sarah Wilson
    Product: Smart Watch
    Issue: The watch battery drains very quickly.
    """,

    """
    Customer: Michael Davis
    Product: Headphones
    Issue: The left headphone is not producing sound.
    """
]

def extract_ticket(ticket, max_attempts=3):

    previous_error = ""

    for attempt in range(1, max_attempts + 1):

        print(f"\nAttempt {attempt}:")

        prompt = f"""
        Extract the following information from the customer ticket.

        Return a JSON object with exactly these fields:
        customer_name, product, issue_type, urgency, summary.

        Rules:
        - customer_name must be a string.
        - product must be a string.
        - issue_type must be a string.
        - urgency must be an integer from 1 to 5.
        - summary must be a string.
        - Do not add extra fields.

        Customer ticket:
        {ticket}

        Previous validation error:
        {previous_error}

        Correct the previous error if one was provided.
        Return only valid JSON.
        """

        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": "You extract customer support ticket data into valid JSON."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            result = response.choices[0].message.content

            
            ticket_info = TicketInfo.model_validate_json(result)

            print("Validation successful!")
            print(ticket_info.model_dump_json(indent=2))

            return {
                "success": True,
                "data": ticket_info.model_dump()
            }

        except ValidationError as error:

            print("Validation error:")
            print(error)

            
            previous_error = str(error)

        except Exception as error:
            print(f"Request failed: {error}")
            return {
                "success": False,
                "error": str(error)
            }

    
    print("Failed after 3 attempts.")

    return {
        "success": False,
        "error": "Validation failed after 3 attempts."
    }



if __name__ == "__main__":

    print("STRUCTURED OUTPUT WITH VALIDATION")
    print("=" * 45)

    results = []

    for index, ticket in enumerate(tickets, start=1):

        print(f"\n\nTICKET {index}")
        print("-" * 45)

        result = extract_ticket(ticket, max_attempts=3)

        results.append(result)

        if result["success"]:
            print("FINAL RESULT: SUCCESS")
        else:
            print("FINAL RESULT: FAILURE")
            print(result["error"])

    successful = sum(1 for result in results if result["success"])

    print("\n\nFINAL SUMMARY")
    print("=" * 45)
    print(f"Total tickets: {len(tickets)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(tickets) - successful}")
