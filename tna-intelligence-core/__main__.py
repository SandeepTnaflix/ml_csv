"""Main entry point for TNA Intelligence Core."""

import asyncio
import argparse
from typing import Optional

from config import get_global_config
from models import get_global_model
from connectors import create_mysql_connector, create_clickhouse_connector
from rag import get_global_embedding_model, get_global_vector_store, create_retriever
from agents import create_dataset_intelligence_agent


async def interactive_mode():
    """Run in interactive mode."""
    print("🚀 TNA Intelligence Core - Interactive Mode")
    print("=" * 60)
    
    # Load configuration
    print("Loading configuration...")
    config = get_global_config()
    
    # Initialize model
    print(f"Loading model: {config.model.name}...")
    model = await get_global_model(config.model.model_dump())
    
    # Initialize connectors
    print("Connecting to databases...")
    mysql_conn = await create_mysql_connector(config.databases['mysql'].model_dump())
    clickhouse_conn = await create_clickhouse_connector(config.databases['clickhouse'].model_dump())
    
    # Initialize RAG (optional)
    retriever = None
    try:
        print("Initializing RAG pipeline...")
        embedding_model = await get_global_embedding_model(config.embeddings.model_dump())
        vector_store = await get_global_vector_store(config.vector_store.model_dump())
        retriever = await create_retriever(embedding_model, vector_store, config.rag.model_dump())
    except Exception as e:
        print(f"⚠️  RAG initialization failed: {e} (continuing without RAG)")
    
    # Initialize agent
    print("Initializing Dataset Intelligence Agent...")
    agent = await create_dataset_intelligence_agent(
        model=model,
        config=config.agents.get('dataset_intelligence', {}).model_dump(),
        mysql_connector=mysql_conn,
        clickhouse_connector=clickhouse_conn,
        retriever=retriever
    )
    
    print("\n✨ System ready! Type your queries below (or 'quit' to exit):\n")
    
    # Interactive loop
    while True:
        try:
            query = input("You: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not query:
                continue
            
            print("\nAgent: ", end="", flush=True)
            
            # Run agent
            response = await agent.run(query)
            print(response.content)
            print()
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
    
    # Cleanup
    await model.unload()
    await mysql_conn.disconnect()
    await clickhouse_conn.disconnect()


async def api_mode(host: str, port: int):
    """Run API server."""
    import uvicorn
    from api.server import app
    
    print(f"🚀 Starting API server on {host}:{port}...")
    
    config = uvicorn.Config(
        app=app,
        host=host,
        port=port,
        log_level="info"
    )
    server = uvicorn.Server(config)
    await server.serve()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="TNA Intelligence Core - AI-powered data intelligence"
    )
    parser.add_argument(
        "--mode",
        choices=["interactive", "api"],
        default="api",
        help="Run mode (default: api)"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="API server host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="API server port (default: 8000)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "interactive":
        asyncio.run(interactive_mode())
    else:
        asyncio.run(api_mode(args.host, args.port))


if __name__ == "__main__":
    main()
