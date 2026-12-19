"""MongoDB connection manager for Beru."""

import logging
import os

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

logger = logging.getLogger("db")

load_dotenv(".env.local")

# The MongoDB connection string
MONGODB_URI = os.getenv("MONGODB_URI", "")

# The database to use for Beru
DB_NAME = "beru_trading_desk"

_client: AsyncIOMotorClient | None = None


def get_client() -> AsyncIOMotorClient | None:
    """Get the AsyncIOMotorClient singleton."""
    global _client
    if not MONGODB_URI:
        logger.warning("MONGODB_URI is not set. Database integration is disabled.")
        return None

    if _client is None:
        try:
            # We add uuidRepresentation to standardise UUID handling across languages if needed
            _client = AsyncIOMotorClient(MONGODB_URI, uuidRepresentation="standard")
            logger.info("MongoDB client initialized.")
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB client: {e}")
            return None
    return _client


def get_db():
    """Get the Beru database instance."""
    client = get_client()
    if client is not None:
        return client[DB_NAME]
    return None


async def close_db_connection():
    """Close the MongoDB connection cleanly."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
        logger.info("MongoDB client connection closed.")
