#!/usr/bin/env python3
"""Example: Using Agenium agents as OpenAI function-calling tools.

Requires OPENAI_API_KEY to be set.
"""

import asyncio
import json

from openai import OpenAI
from openai_agenium import AgeniumBridge


async def main() -> None:
    # 1. Create bridge
    bridge = AgeniumBridge()

    # 2. Discover agents and generate tool definitions
    tools = await bridge.discover_tools([
        "agent://search.agenium",
        "agent://weather.agenium",
    ])

    if not tools:
        print("No tools discovered. Make sure agents are registered in DNS.")
        return

    print(f"Discovered {len(tools)} tool(s):")
    for t in tools:
        print(f"  - {t['function']['name']}: {t['function']['description']}")

    # 3. Use with OpenAI
    client = OpenAI()
    messages = [{"role": "user", "content": "Search for recent AI papers about agents"}]

    response = client.chat.completions.create(
        model="gpt-4",
        messages=messages,
        tools=tools,
    )

    choice = response.choices[0]

    # 4. If the model wants to call tools, execute them
    if choice.message.tool_calls:
        print(f"\nModel wants to call {len(choice.message.tool_calls)} tool(s):")
        for tc in choice.message.tool_calls:
            print(f"  → {tc.function.name}({tc.function.arguments})")

        results = await bridge.execute(choice.message.tool_calls)

        # 5. Feed results back to OpenAI
        messages.append(choice.message)  # type: ignore[arg-type]
        for r in results:
            messages.append({
                "role": "tool",
                "tool_call_id": r.tool_call_id,
                "content": json.dumps(r.result) if r.success else f"Error: {r.error}",
            })

        final = client.chat.completions.create(
            model="gpt-4",
            messages=messages,
        )
        print(f"\nFinal answer:\n{final.choices[0].message.content}")
    else:
        print(f"\nDirect answer:\n{choice.message.content}")


if __name__ == "__main__":
    asyncio.run(main())
