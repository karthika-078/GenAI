import os
import json
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI



BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY is missing. Check task3/.env")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

customers = {
    1: {
        "customer_id": 1,
        "name": "John Smith",
        "plan": "Basic",
        "email": "john@example.com"
    },
    2: {
        "customer_id": 2,
        "name": "Mary Johnson",
        "plan": "Premium",
        "email": "mary@example.com"
    },
    3: {
        "customer_id": 3,
        "name": "David Brown",
        "plan": "Standard",
        "email": "david@example.com"
    }
}



def get_customer(customer_id):
    try:
        customer_id = int(customer_id)

        customer = customers.get(customer_id)

        if customer is None:
            return {
                "success": False,
                "error": f"Customer {customer_id} was not found."
            }

        return {
            "success": True,
            "data": customer
        }

    except (ValueError, TypeError):
        return {
            "success": False,
            "error": "Invalid customer ID."
        }




DB_PATH = BASE_DIR / "orders.db"


def initialize_database():
    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            status TEXT
        )
    """)

    sample_orders = [
        (1040, 1, "Processing"),
        (1041, 3, "Shipped"),
        (1042, 2, "Out for delivery"),
        (1043, 1, "Delivered"),
        (1044, 3, "Pending")
    ]

    cursor.executemany("""
        INSERT OR IGNORE INTO orders
        (order_id, customer_id, status)
        VALUES (?, ?, ?)
    """, sample_orders)

    connection.commit()
    connection.close()




def get_order_status(order_id):
    try:
        order_id = int(order_id)

        connection = sqlite3.connect(DB_PATH)
        connection.row_factory = sqlite3.Row

        cursor = connection.cursor()

        cursor.execute(
            "SELECT order_id, customer_id, status FROM orders WHERE order_id = ?",
            (order_id,)
        )

        order = cursor.fetchone()
        connection.close()

        if order is None:
            return {
                "success": False,
                "error": f"Order {order_id} was not found."
            }

        return {
            "success": True,
            "data": dict(order)
        }

    except (ValueError, TypeError):
        return {
            "success": False,
            "error": "Invalid order ID."
        }

    except sqlite3.Error:
        return {
            "success": False,
            "error": "Database error while retrieving order."
        }




tools = [
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Get customer details including their name, plan and email.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "integer",
                        "description": "The customer ID"
                    }
                },
                "required": ["customer_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get the delivery status of an order using its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "The order ID"
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False
            }
        }
    }
]

def execute_tool(tool_name, arguments):
    try:
        if tool_name == "get_customer":
            return get_customer(arguments.get("customer_id"))

        elif tool_name == "get_order_status":
            return get_order_status(arguments.get("order_id"))

        else:
            return {
                "success": False,
                "error": f"Unknown tool: {tool_name}"
            }

    except Exception:
        return {
            "success": False,
            "error": "Tool execution failed."
        }




def ask_assistant(user_question):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a customer support assistant. "
                "Use the available tools whenever customer or order information "
                "is requested. You may call multiple tools for one question. "
                "Only report information returned by the tools. "
                "If a tool returns an error, explain it clearly."
            )
        },
        {
            "role": "user",
            "content": user_question
        }
    ]

    try:
        
        for _ in range(5):

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0
            )

            assistant_message = response.choices[0].message

            
            if not assistant_message.tool_calls:
                return assistant_message.content or "No answer was returned."

            
            messages.append(
                assistant_message.model_dump(exclude_none=True)
            )

            
            for tool_call in assistant_message.tool_calls:

                tool_name = tool_call.function.name

                try:
                    arguments = json.loads(
                        tool_call.function.arguments or "{}"
                    )
                except json.JSONDecodeError:
                    arguments = {}

                print(f"\nTool: {tool_name}({arguments})")

                result = execute_tool(tool_name, arguments)

                print("Structured result:")
                print(json.dumps(result, indent=2))

                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

        return "Maximum tool-call rounds reached. Please try again."

    except Exception as error:
        return f"Assistant request failed: {error}"


if __name__ == "__main__":

    initialize_database()

    print("=" * 55)
    print("CUSTOMER AND ORDER TOOL CALLING")
    print("=" * 55)

    question = "Which plan is customer 2 on and where is order 1042?"

    print("\nUser:", question)

    answer = ask_assistant(question)

    print("\nAnswer:", answer)

    # Test an unknown customer ID
    print("\n" + "=" * 55)
    print("UNKNOWN CUSTOMER TEST")
    print("=" * 55)

    print(json.dumps(get_customer(999), indent=2))

    # Test a non-existent order ID
    print("\n" + "=" * 55)
    print("UNKNOWN ORDER TEST")
    print("=" * 55)

    print(json.dumps(get_order_status(9999), indent=2))

    
    print("\n" + "=" * 55)
    print("UNKNOWN TOOL TEST")
    print("=" * 55)

    print(json.dumps(
        execute_tool("delete_customer", {"customer_id": 2}),
        indent=2
    ))