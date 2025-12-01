#!/usr/bin/env python3
"""
CLI Query Tool
==============

Command-line interface for querying the TNA Intelligence Core.

Usage:
    python -m scripts.query "Analyze patterns for video_id=12345"
    python -m scripts.query --agent dataset_intelligence "Get dataset summary"
    python -m scripts.query --video-id 12345 "Analyze this video"
"""

import argparse
import asyncio
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.config import get_config
from core.orchestrator import AgentOrchestrator


async def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Query the TNA Intelligence Core"
    )
    
    parser.add_argument(
        "query",
        type=str,
        help="The query to process"
    )
    
    parser.add_argument(
        "--agent", "-a",
        type=str,
        default=None,
        help="Specific agent to use"
    )
    
    parser.add_argument(
        "--video-id", "-v",
        type=int,
        default=None,
        help="Video ID for context"
    )
    
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default=None,
        help="Dataset name for context"
    )
    
    parser.add_argument(
        "--json", "-j",
        action="store_true",
        help="Output as JSON"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show execution steps"
    )
    
    args = parser.parse_args()
    
    # Build context
    context = {}
    if args.video_id:
        context["video_id"] = args.video_id
    if args.dataset:
        context["dataset"] = args.dataset
    
    # Initialize orchestrator
    print("Initializing TNA Intelligence Core...")
    config = get_config()
    orchestrator = AgentOrchestrator(config)
    await orchestrator.initialize()
    
    # Run query
    print(f"\nProcessing query: {args.query}\n")
    print("-" * 60)
    
    if args.agent:
        result = await orchestrator.run_single_agent(
            agent_name=args.agent,
            query=args.query,
            context=context if context else None
        )
        
        if args.json:
            output = {
                "success": result.success,
                "agent": args.agent,
                "response": result.result.response if result.result else None,
                "execution_time_ms": result.execution_time_ms
            }
            print(json.dumps(output, indent=2))
        else:
            if result.success and result.result:
                print(result.result.response)
                if args.verbose:
                    print("\n--- Execution Steps ---")
                    for step in result.result.steps:
                        print(f"  {step.step_number}. {step.action}: {step.content[:100]}")
            else:
                print(f"Error: {result.error}")
    else:
        result = await orchestrator.run(
            query=args.query,
            context=context if context else None,
            agents=[args.agent] if args.agent else None
        )
        
        if args.json:
            output = {
                "success": result.success,
                "response": result.final_response,
                "agents_used": result.metadata.get("agents_used", []),
                "total_time_ms": result.total_time_ms
            }
            print(json.dumps(output, indent=2))
        else:
            print(result.final_response)
            if args.verbose:
                print(f"\n--- Metadata ---")
                print(f"Agents used: {result.metadata.get('agents_used', [])}")
                print(f"Total time: {result.total_time_ms:.2f}ms")
    
    print("\n" + "-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
